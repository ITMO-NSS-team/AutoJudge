import asyncio
from unittest.mock import MagicMock, patch

from autojudge.db.db_tools import get_content_function


def test_requested_table_and_state_are_preserved():
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchone.return_value = ({"evidence": "original"},)
    with patch("autojudge.db.db_tools.psycopg2.connect", return_value=conn):
        result = asyncio.run(get_content_function(None, "trace_2", "who_when"))
    query, params = cur.execute.call_args.args
    assert "who_when" in repr(query)
    assert params == ("trace_2",)
    assert result.content == {"evidence": "original"}
    conn.close.assert_called_once()


def test_invalid_table_does_not_connect():
    with patch("autojudge.db.db_tools.psycopg2.connect") as connect:
        result = asyncio.run(get_content_function(None, "trace_2", "who_when; DROP TABLE who_when"))
    connect.assert_not_called()
    assert result.content is None


def test_missing_and_query_error_close_connection():
    for error in (False, True):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value = None
        if error:
            cur.execute.side_effect = RuntimeError("database unavailable")
        with patch("autojudge.db.db_tools.psycopg2.connect", return_value=conn):
            result = asyncio.run(get_content_function(None, "trace_2", "who_when"))
        assert result.content is None
        conn.close.assert_called_once()
