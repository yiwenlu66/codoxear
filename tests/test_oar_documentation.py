"""Exercise the rendered setup instructions, not README source formatting."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess


class _OarSection(HTMLParser):
    def __init__(self):
        super().__init__()
        self.heading = False
        self.in_oar = False
        self.heading_text = ""
        self.text = []
        self.commands = []
        self.code = False

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self.heading = True
            self.in_oar = False
            self.heading_text = ""
        if tag == "code":
            self.code = True

    def handle_endtag(self, tag):
        if tag == "h2":
            self.heading = False
            self.in_oar = self.heading_text == "OAR backend (experimental)"
        if tag == "code":
            self.code = False

    def handle_data(self, data):
        if self.heading:
            self.heading_text += data
        elif self.in_oar:
            self.text.append(data)
            if self.code:
                self.commands.append(data)


def test_rendered_oar_setup_explains_headless_tool_authority():
    root = Path(__file__).resolve().parents[1]
    rendered = subprocess.run(["node", "-e", """
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync('codoxear/static/vendor/marked.min.js', 'utf8'), ctx);
process.stdout.write(ctx.marked.parse(fs.readFileSync('README.md', 'utf8')));
"""], cwd=root, capture_output=True, text=True, check=True).stdout
    section = _OarSection()
    section.feed(rendered)
    assert "agy acp" in section.commands
    assert "--dangerously-skip-permissions" in section.commands
    assert "so tool calls run unsupervised in the session workspace without interactive permission prompts." in "".join(section.text)
