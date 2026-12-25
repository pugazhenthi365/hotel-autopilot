# Hotel autopilot

A program that runs a 20-room hotel for a day through its API. It gives arriving guests a room, follows
their comments, sends the cleaners and the repair person, answers messages, and reacts to an emergency notice.

## Run it

You need Python 3.9 or newer. There is nothing to install.

1. Make a file called `key.txt` in this folder and paste your hotel key into it.
2. Test the key: `python hotel_bot.py --check`
3. Start a day on the task page, then run: `python hotel_bot.py`

Type `help` while it runs to see the commands, for example `close floor 3` or `move B12 203`.
A person can step in at any time.

## How it works

Every second the program does four things.

1. **Listen.** It reads new events and the live room list. The booking report can be an hour old, so newer events win.
2. **Plan.** It matches all guests still to come with all rooms at once, using the Hungarian algorithm. A room that is
   too small, or not step-free when needed, is never allowed. Ignoring a comment, making a guest wait, or using a
   bigger room than needed each has a cost, and the cheapest full plan wins.
3. **Act.** It cleans the rooms that are needed soonest first, and handles the most urgent repair first.
4. **Log.** Everything is written to `logs/` to review afterwards.

Safety rules are in code, not left to AI: refunds are never promised, and refund or safety messages always go to a manager.

## Tech

Python standard library only. The API is old and sometimes fails, so requests are limited to under 5 a second and
retried, and one failed job never stops the others.

An AI service is optional, for reading messages and comments. Set `AI_BASE_URL`, `AI_API_KEY` and `AI_MODEL` for
any service with an OpenAI-style chat API. If it is off, slow or wrong, the built-in rules are used.

## Result

Practice days: 88, 100 and 100 out of 100. Final run: 87 out of 100. No guest was listed as leaving without a room.

## What I learned in the final run

- The notice said nobody may stay *above* floor 3. The program read "floor 3" and closed the wrong floor, so I
  corrected it with two typed commands (`open floor 3`, `close floor 4`). The manual commands were worth building.
- The word rules missed messages written in an unusual way, such as "the unit on the wall just blows warm air",
  and a message in Hindi.
- Next step: turn on the AI service for reading messages, comments and notices, keep the rules as a safety net,
  and ask a person when the two disagree.
