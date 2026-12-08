# Unread completed replies

A number on a sidebar session card counts completed assistant replies awaiting review. Zero hides the badge; its tooltip explains the number. Commentary, tool activity, subagent traffic and merely becoming idle do not add unread replies.

The busy/idle dot keeps its existing meaning. A session can be busy while earlier replies remain unread.

## When replies become read

Selecting a session reads it: every completed reply the session already held when it was opened is acknowledged, whatever position the transcript is restored to (a fresh live tail, the reading position you left it at, or an older history page). One switch acknowledges exactly that moment — output that arrives afterwards is unread again.

Everything else reads through the content shown: reaching the latest transcript content in a visible, uncovered browser acknowledges the replies it contains. Background tabs, open file/image viewers and a phone's open sidebar drawer do not acknowledge covered output, and a reply arriving while you are scrolled up stays unread until you reach it.

Acknowledgment stops at the rendered snapshot: replies beyond the acknowledged cursor stay unread until they are shown. Counts and read state are shared between devices and survive reloads and server restarts.

Existing history from before the feature's introduction starts read. New replies count even if a session's first reply arrives before its transcript is discovered. Starting a new conversation creates a separate unread history; resuming the same conversation preserves its read state.

## Ordering

Unread counts do not add a sorting rule. Existing recency, manual priority, snooze and dependency ordering remain in effect. New activity can still move a session under those rules; reading it does not move it merely because its unread count cleared.
