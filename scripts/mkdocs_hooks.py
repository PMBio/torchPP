"""MkDocs hook: make the repository-relative links of the Markdown docs work on the site.

The pages link to source files outside ``docs/`` (``../torchpp/...``), which render on GitHub
but are not part of the site. They are rewritten to GitHub URLs. Links to the notebooks are
rewritten to the notebook pages.
"""

import re

REPO_URL = "https://github.com/PMBio/torchPP/blob/main/"
_LINK = re.compile(r"\]\(\.\./([^)\s]+)\)")


def _rewrite(match: "re.Match[str]") -> str:
    target = match.group(1)
    if target.startswith("examples/") and target.split("#")[0].endswith(".ipynb"):
        return f"](examples/{target[len('examples/'):]})"
    return f"]({REPO_URL}{target})"


def on_page_markdown(markdown, **kwargs):
    return _LINK.sub(_rewrite, markdown)
