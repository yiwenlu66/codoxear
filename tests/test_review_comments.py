"""VM harness tests for review comments store and formatter."""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "codoxear" / "static"

STORE_SOURCE = (STATIC / "app_review_comments_store.js").read_text(encoding="utf-8")
FORMAT_SOURCE = (STATIC / "app_review_format.js").read_text(encoding="utf-8")


def test_store_add_and_get():
    """Store adds drafts and retrieves by session."""
    # Strip export statement for VM execution
    store_code = STORE_SOURCE.replace('export { createReviewCommentsStore };', '')
    
    script = f"""
    const vm = require("vm");
    const store = {{}};
    const ctx = {{
      localStorage: {{
        getItem: (k) => store[k],
        setItem: (k, v) => {{ store[k] = v; }},
      }},
    }};
    vm.createContext(ctx);
    vm.runInContext({json.dumps(store_code)}, ctx);
    
    const reviewStore = ctx.createReviewCommentsStore({{
      storageGetItem: (k) => ctx.localStorage.getItem(k),
      storageSetItem: (k, v) => ctx.localStorage.setItem(k, v),
    }});
    
    const item = reviewStore.add({{
      sessionId: "s1",
      source: "transcript",
      kind: "message",
      anchor: {{ messageId: "m1" }},
      quote: "test quote",
      comment: "test comment",
    }});
    
    const items = reviewStore.get("s1");
    
    console.log(JSON.stringify({{
      addedId: item.id,
      addedOrder: item.order,
      retrievedCount: items.length,
      retrievedComment: items[0].comment,
    }}));
    """
    
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, f"Script failed: {result.stderr}"
    
    data = json.loads(result.stdout.strip())
    assert data["addedId"].startswith("c")
    assert data["addedOrder"] == 1
    assert data["retrievedCount"] == 1
    assert data["retrievedComment"] == "test comment"


def test_store_remove():
    """Store removes drafts by id."""
    store_code = STORE_SOURCE.replace('export { createReviewCommentsStore };', '')
    
    script = f"""
    const vm = require("vm");
    const store = {{}};
    const ctx = {{
      localStorage: {{
        getItem: (k) => store[k],
        setItem: (k, v) => {{ store[k] = v; }},
      }},
    }};
    vm.createContext(ctx);
    vm.runInContext({json.dumps(store_code)}, ctx);
    
    const reviewStore = ctx.createReviewCommentsStore({{
      storageGetItem: (k) => ctx.localStorage.getItem(k),
      storageSetItem: (k, v) => ctx.localStorage.setItem(k, v),
    }});
    
    const item1 = reviewStore.add({{
      sessionId: "s1",
      source: "transcript",
      kind: "message",
      quote: "q1",
      comment: "c1",
    }});
    
    const item2 = reviewStore.add({{
      sessionId: "s1",
      source: "transcript",
      kind: "message",
      quote: "q2",
      comment: "c2",
    }});
    
    reviewStore.remove(item1.id);
    const remaining = reviewStore.get("s1");
    
    console.log(JSON.stringify({{
      count: remaining.length,
      firstComment: remaining[0].comment,
      firstOrder: remaining[0].order,
    }}));
    """
    
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, f"Script failed: {result.stderr}"
    
    data = json.loads(result.stdout.strip())
    assert data["count"] == 1
    assert data["firstComment"] == "c2"
    assert data["firstOrder"] == 1  # renumbered


def test_formatter_transcript_items():
    """Formatter produces spec-compliant output for transcript items."""
    format_code = FORMAT_SOURCE.replace('export { formatReviewComments };', '')
    
    script = f"""
    const vm = require("vm");
    const ctx = {{}};
    vm.createContext(ctx);
    vm.runInContext({json.dumps(format_code)}, ctx);
    
    const items = [
      {{
        source: "transcript",
        kind: "message",
        quote: "line one\\nline two",
        comment: "my comment",
        order: 1,
      }},
    ];
    
    const formatted = ctx.formatReviewComments(items);
    console.log(JSON.stringify({{ formatted }}));
    """
    
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, f"Script failed: {result.stderr}"
    
    data = json.loads(result.stdout.strip())
    text = data["formatted"]
    
    assert "comments/questions on previous responses:" in text
    assert "> line one" in text
    assert "> line two" in text
    assert "comment: my comment" in text


def test_formatter_file_items():
    """Formatter groups file items by path."""
    format_code = FORMAT_SOURCE.replace('export { formatReviewComments };', '')
    
    script = f"""
    const vm = require("vm");
    const ctx = {{}};
    vm.createContext(ctx);
    vm.runInContext({json.dumps(format_code)}, ctx);
    
    const items = [
      {{
        source: "file",
        path: "/path/to/file.js",
        quote: "code snippet",
        location: "lines 10–12",
        comment: "needs fix",
        order: 1,
      }},
    ];
    
    const formatted = ctx.formatReviewComments(items);
    console.log(JSON.stringify({{ formatted }}));
    """
    
    import subprocess
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, f"Script failed: {result.stderr}"
    
    data = json.loads(result.stdout.strip())
    text = data["formatted"]
    
    assert "comments/questions on /path/to/file.js:" in text
    assert "(lines 10–12)" in text
    assert "> code snippet" in text
    assert "comment: needs fix" in text


if __name__ == "__main__":
    test_store_add_and_get()
    test_store_remove()
    test_formatter_transcript_items()
    test_formatter_file_items()
    print("All review comments tests passed")
