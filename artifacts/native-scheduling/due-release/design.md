# Cost of a separate queue model for Small, release build (DUE-RELEASE)

Written 2026-12-23 before any timing. CPU only, invented reviews only, in a separate copy of the build 126 source
(98489228), inside the scope of D-1217-06. No app change, no profile, no release.

**Question.** The proposed fix for moving due counts (D-1217-12) keeps prior Small Instant (SM113) to choose and order
the due cards at the last completed answer, and uses the session-input Small (SM205) only for the card on screen. What
does that third state cost next to what the app does today?

**Setups**, all at the app's six-bit state format:
- today: Small two-head (SM118) with prior Small Instant (SM113), as build 126 ships;
- new: session-input two-head (SM195) with session-input Instant (SM205), as build 125 shipped;
- fix: new plus SM113 on its own.

**Fixture.** 2,000 invented cards with 3 to 10 past reviews each, then 40 answers chosen lowest recall first.
Runs with one thread and with the default thread count.

**Measured.** Full history replay, time per answer, scoring the whole queue, scoring one card, saving and restoring,
serialized state size. Then, at 82%, whether the due set and order change 5, 60 and 600 idle seconds after an answer
for today and new, and whether the anchored set and order survive a restore and an undo exactly.

**Reading.** Report the fix against today. Worth building in the app if an answer plus its queue refresh costs at most
1.25 times today's, one added answer costs under 5 ms with one thread, and restore and undo reproduce the anchored
order bit for bit. Synthetic timings do not cover the desktop, real guards, phones or achieved retention.
