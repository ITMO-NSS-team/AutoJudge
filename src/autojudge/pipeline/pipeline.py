from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image

from autojudge.utils.logger import get_artifact_path, get_logger

from .node import AgentNode
from .node_session import NodeExecution, NodeSession
from .types import CostBreakdown, ExecutionLevels, NodeExecutionResult, NodeTrace, PipelineTrace

logger = get_logger()


class Pipeline:
    """Pipeline for executing DAG of agents."""

    def __init__(
        self,
        execution_order: list[AgentNode],
        *,
        runtime_context: Any = None,
    ):
        self.execution_order = execution_order
        self.runtime_context = runtime_context
        self.node_session = NodeSession()

        # Pipeline trace and unique Decision batch ledger
        self._trace: Optional[PipelineTrace] = None
        self._batch_records: dict[str, Any] = {}

        # Compute execution levels for parallel execution
        self._execution_levels = self._compute_execution_levels()

    def _compute_execution_levels(self) -> ExecutionLevels:
        """
        Group nodes by execution levels for concurrent execution.
        """
        if not self.execution_order:
            return []

        # Compute level for each node
        levels_map: dict[str, int] = {}

        def compute_level(node: AgentNode) -> int:
            """Recursively compute the execution level of a node."""
            if node.id in levels_map:
                return levels_map[node.id]

            # Entry nodes (no parents) are at level 0
            if not node.parents:
                levels_map[node.id] = 0
                return 0

            # Level = max(parent levels) + 1
            parent_levels = [compute_level(parent) for parent in node.parents]
            level = max(parent_levels) + 1
            levels_map[node.id] = level
            return level

        # Compute levels for all nodes
        for node in self.execution_order:
            compute_level(node)

        # Group nodes by their levels
        max_level = max(levels_map.values()) if levels_map else 0
        levels: ExecutionLevels = [[] for _ in range(max_level + 1)]

        for node in self.execution_order:
            level = levels_map[node.id]
            levels[level].append(node)

        return levels

    def record_batch(self, batch_result: Any) -> None:
        """Record a physical Decisions batch once so shared nodes are not double-counted."""
        self._batch_records[batch_result.batch_id] = batch_result

    def record_node_result(self, node: AgentNode, exec_res: NodeExecutionResult) -> Any:
        """Store usage, node trace, batch receipts, and session output for one node."""
        node._usage = exec_res.usage

        metadata = dict(exec_res.metadata)
        batch_results = metadata.pop("batch_results", None)
        if batch_results:
            for batch in batch_results:
                self.record_batch(batch)
            metadata["batch_ids_recorded"] = True

        node_trace = NodeTrace(
            node_id=node.id,
            node_name=node.name,
            model=node.model,
            message_history=exec_res.message_history,
            usage=exec_res.usage,
            batch_id=exec_res.batch_id,
            provider_cost_usd=exec_res.provider_cost_usd,
            cost_complete=exec_res.cost_complete,
            cost_source=exec_res.cost_source,
            attempts=exec_res.attempts,
            metadata=metadata,
        )

        if self._trace is not None:
            self._trace.node_traces.append(node_trace)

        execution = NodeExecution(
            node_id=node.id,
            node_name=node.name,
            output=exec_res.output,
        )
        self.node_session.add_node_execution(execution)
        return exec_res.output

    async def _execute_node(self, node: AgentNode) -> Any:
        """Execute a single node."""
        # Check if already executed
        if node.id in self.node_session.node_executions:
            logger.debug(
                f"Node '{node.name}' already executed, returning cached result"
            )
            return self.node_session.node_executions[node.id].output

        # Validate that all dependencies are satisfied
        self.node_session.validate_dependencies(node)

        # Build input for this node
        node_input = self.node_session.get_input_for_node(node)

        # Execute agent
        logger.info(f"Executing node: {node.name} (id: {node.id})")
        exec_res = await node.execute(node_input, self.runtime_context)
        logger.info(f"Completed node: {node.name} (id: {node.id})")

        return self.record_node_result(node, exec_res)

    async def _execute_level(
        self, level_nodes: list[AgentNode], level_idx: int = 0
    ) -> None:
        """Execute all nodes in a level concurrently, coalescing batchable Decision nodes."""
        if not level_nodes:
            return

        batch_groups: dict[Any, list[AgentNode]] = {}
        remaining: list[AgentNode] = []
        for node in level_nodes:
            if (
                node.id not in self.node_session.node_executions
                and self.runtime_context is not None
                and hasattr(node, "can_batch")
                and node.can_batch(self.runtime_context)
            ):
                self.node_session.validate_dependencies(node)
                key = node.batch_group_key(self.runtime_context)
                batch_groups.setdefault(key, []).append(node)
            else:
                remaining.append(node)

        tasks: list[Any] = []
        task_labels: list[str] = []
        if batch_groups and hasattr(self.runtime_context, "execute_batch_group"):
            for group_nodes in batch_groups.values():
                tasks.append(
                    self.runtime_context.execute_batch_group(
                        group_nodes, level_idx=level_idx, pipeline=self
                    )
                )
                task_labels.append(",".join(n.name for n in group_nodes))
        else:
            remaining = level_nodes

        for node in remaining:
            tasks.append(self._execute_node(node))
            task_labels.append(node.name)

        if len(level_nodes) > 1:
            node_names = [f"{node.name} (id: {node.id})" for node in level_nodes]
            logger.info(
                f"Executing {len(level_nodes)} nodes concurrently: {', '.join(node_names)}"
            )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        errors = []
        for label, result in zip(task_labels, results):
            if isinstance(result, Exception):
                logger.error(f"Node '{label}' failed with error: {result}")
                errors.append((label, result))

        if errors:
            error_details = "; ".join([f"{name}: {err}" for name, err in errors])
            raise RuntimeError(
                f"Failed to execute level with {len(errors)} error(s): {error_details}"
            )

    async def ainvoke(self, query: Any) -> Any:
        """Asynchronous pipeline execution."""
        query_str = str(query)
        self.node_session.set_original_query(query_str)
        self._batch_records = {}

        self._trace = PipelineTrace(
            session_id=self.node_session.session_id,
            original_query=query_str,
            node_traces=[],
            final_output=None,
        )

        logger.info("Starting pipeline execution")

        opened = False
        if self.runtime_context is not None and hasattr(self.runtime_context, "bind_session"):
            self.runtime_context.bind_session(self.node_session)
        if self.runtime_context is not None and hasattr(self.runtime_context, "open"):
            await self.runtime_context.open()
            opened = True
        try:
            for level_idx, level_nodes in enumerate(self._execution_levels):
                logger.info(f"Executing level {level_idx} with {len(level_nodes)} node(s)")
                await self._execute_level(level_nodes, level_idx=level_idx)
                logger.info(f"Completed level {level_idx}")

            final_node = self.execution_order[-1]
            final_output = self.node_session.node_executions[final_node.id].output
            self._trace.final_output = final_output

            logger.info(f"Pipeline completed. Final result from: {final_node.name}")
            return final_output
        finally:
            if opened and hasattr(self.runtime_context, "close"):
                await self.runtime_context.close()

    def invoke(self, query: Any) -> Any:
        """Synchronous pipeline execution."""
        return asyncio.run(self.ainvoke(query))

    @property
    def trace(self) -> Optional[PipelineTrace]:
        """Get pipeline execution trace."""
        return self._trace

    @property
    def input_tokens(self) -> int:
        """Total input tokens used across all nodes."""
        return sum(node.input_tokens for node in self.execution_order)

    @property
    def output_tokens(self) -> int:
        """Total output tokens generated across all nodes."""
        return sum(node.output_tokens for node in self.execution_order)

    @property
    def total_tokens(self) -> int:
        """Total tokens (input + output) across all nodes."""
        return self.input_tokens + self.output_tokens

    def cost_summary(self) -> dict[str, Any]:
        """Return exact provider receipts plus Chat catalog estimates without double-counting."""
        batches = list(self._batch_records.values())
        provider_cost = sum(float(batch.recorded_cost_usd) for batch in batches)
        cost_complete = all(bool(batch.cost_complete) for batch in batches)
        decision_attempts = sum(len(batch.attempts) or 1 for batch in batches)

        receipt_node_ids: set[str] = set()
        if self._trace is not None:
            for nt in self._trace.node_traces:
                if not nt.cost_complete:
                    cost_complete = False
                if nt.cost_source == "provider_receipt":
                    receipt_node_ids.add(nt.node_id)
                    if (
                        nt.provider_cost_usd is not None
                        and not nt.metadata.get("batch_ids_recorded")
                        and (nt.batch_id is None or nt.batch_id not in self._batch_records)
                    ):
                        provider_cost += float(nt.provider_cost_usd)

        chat_input = 0.0
        chat_output = 0.0
        chat_calls = 0
        for node in self.execution_order:
            if getattr(node, "is_decision_node", False):
                continue
            if node._usage is not None:
                chat_calls += int(getattr(node._usage, "requests", 1) or 1)
            if node.id in receipt_node_ids:
                continue
            node_cost = node.cost
            chat_input += node_cost.input_price
            chat_output += node_cost.output_price

        chat_cost = chat_input + chat_output
        recorded_cost = provider_cost + chat_cost
        return {
            "recorded_cost_usd": recorded_cost,
            "cost_usd": recorded_cost if cost_complete else None,
            "cost_complete": cost_complete,
            "http_calls": len(batches) + chat_calls,
            "decision_batches": len(batches),
            "decision_attempts": decision_attempts,
            "chat_calls": chat_calls,
            "by_source": {
                "provider_receipt": provider_cost,
                "catalog_estimate": chat_cost,
            },
            "batches": [
                {
                    "batch_id": b.batch_id,
                    "stage": b.stage,
                    "question_ids": b.question_ids,
                    "recorded_cost_usd": b.recorded_cost_usd,
                    "cost_complete": b.cost_complete,
                    "status": b.status,
                }
                for b in batches
            ],
        }

    @property
    def cost(self) -> CostBreakdown:
        """Total cost breakdown for pipeline execution."""
        total_input = 0.0
        total_output = 0.0

        for node in self.execution_order:
            if getattr(node, "is_decision_node", False):
                continue
            node_cost = node.cost
            total_input += node_cost.input_price
            total_output += node_cost.output_price

        provider_cost = self.cost_summary()["by_source"]["provider_receipt"]
        total_input += provider_cost

        return CostBreakdown(
            input_price=total_input,
            output_price=total_output,
            total_price=total_input + total_output,
        )

    def to_mermaid_lr(
        self, visualize: bool = True, output_path: Optional[str] = None
    ) -> str:
        """Generate Mermaid diagram in LR format. Optionally save as PNG image."""
        lines = ["graph LR"]

        # Create node map
        node_map = {node.id: node for node in self.execution_order}

        # Collect all edges
        edges = []
        all_nodes = set()

        for node in self.execution_order:
            all_nodes.add(node.id)

            # Add edges from this node to its children
            for child in node.children:
                edges.append((node.id, child.id))
                all_nodes.add(child.id)

        # If no edges, show standalone nodes
        if not edges:
            for node in self.execution_order:
                safe_name = node.name.replace(" ", "_")
                lines.append(f"    {node.id}[{safe_name}]")
        else:
            # Add edges
            for parent_id, child_id in edges:
                parent_node = node_map[parent_id]
                child_node = node_map[child_id]

                # Create safe node identifiers and labels
                parent_safe = parent_node.name.replace(" ", "_")
                child_safe = child_node.name.replace(" ", "_")

                lines.append(
                    f"    {parent_id}[{parent_safe}] --> {child_id}[{child_safe}]"
                )

        mermaid_graph = "\n".join(lines)

        # Generate visualization if requested
        if visualize:
            self._save_mermaid_graph(mermaid_graph, output_path)

        return mermaid_graph

    def _save_mermaid_graph(
        self, graph: str, output_path: Optional[str] = None
    ) -> None:
        """Convert mermaid graph to PNG and save it in session directory."""

        try:
            # Use session directory if no path specified
            if output_path is None:
                output_file = get_artifact_path("pipeline_graph.png")
            else:
                output_file = Path(output_path)
                output_file.parent.mkdir(parents=True, exist_ok=True)

            # Encode graph to base64
            graphbytes = graph.encode("utf8")
            base64_bytes = base64.urlsafe_b64encode(graphbytes)
            base64_string = base64_bytes.decode("ascii")

            # Get image from mermaid.ink API
            response = requests.get(
                f"https://mermaid.ink/img/{base64_string}", timeout=30
            )
            response.raise_for_status()

            # Save image
            img = Image.open(io.BytesIO(response.content))
            img.save(output_file, "PNG")

            logger.info(f"Saved pipeline graph to {output_file}")

        except Exception as e:
            logger.error(f"Failed to generate or save graph image: {e}")
