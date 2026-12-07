# Unread completed replies

A number on a sidebar session card counts completed assistant replies awaiting review. Zero hides the badge; its tooltip explains the number. Commentary, tool activity, subagent traffic and merely becoming idle do not add unread replies.

The busy/idle dot keeps its existing meaning. A session can be busy while earlier replies remain unread.

## When replies become read

Reaching the latest transcript content in a visible, uncovered browser acknowledges replies through the content shown. Selecting a session while reading older history does not clear its count. Background tabs, open file/image viewers and a phone's open sidebar drawer do not acknowledge covered output.

Acknowledgment stops at the displayed snapshot: a newer reply arriving on the server remains unread until it is shown. Counts and read state are shared between devices and survive reloads and server restarts.

Existing history from before the feature's introduction starts read. New replies count even if a session's first reply arrives before its transcript is discovered. Starting a new conversation creates a separate unread history; resuming the same conversation preserves its read state.

## Ordering

Unread counts do not add a sorting rule. Existing recency, manual priority, snooze and dependency ordering remain in effect. New activity can still move a session under those rules; reading it does not move it merely because its unread count cleared.
