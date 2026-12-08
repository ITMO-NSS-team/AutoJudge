"WW agent identity normalization, independent of labels and model/provider."

import re
import unicodedata

SCORING_VERSION = "ww-agent-normalized-v1"
# These are message-role qualifiers, not alternative blame assignments.
_ROLE_SUFFIX = re.compile(
    (
        "\\s*\\((?:thought|analysis|termination[\\s_-]+co"
        "ndition|final[\\s_-]+answer|action|(?:->|→)\\s*"
        "[\\w -]+)\\)\\s*$"
    ),
    re.I,
)


def canonical_agent(value):
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value).strip()
    text = text.strip("`\"' ").replace("**", "").strip()
    text = _ROLE_SUFFIX.sub("", text).strip()
    # Only spelling/formatting: no fuzzy matching, synonyms or expert suffix
    # removal.
    if not text or not re.fullmatch(r"[\w\s-]+", text):
        return None
    return re.sub(r"[\s_-]+", "", text).casefold()


def agent_matches(prediction, reference):
    left, right = canonical_agent(prediction), canonical_agent(reference)
    return left is not None and right is not None and left == right


def field_matches(result, field):
    pred, ref = result.get("prediction", {}), result.get("reference", {})
    if field == "agent":
        return agent_matches(pred.get(field), ref.get(field))
    return field in pred and field in ref and pred[field] == ref[field]
