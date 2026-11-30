# Why FSRS has a lower workload than SM-2

I replayed the pre-FSRS review histories of 3,433 Anki users (from a public dataset of 10,000) through SM-2 and FSRS.

**Two capitals.** SM-2 grows every card's interval by the same 250% ease. "Capital of France?" keeps coming back while you still know it at about 95%; "Capital of Burkina Faso?" fades faster and is met at about 86% recall. FSRS shows Paris less and Ouagadougou more, both near your target.

**Results.**

- **Same number of cards memorized:** FSRS has a 9% to 16% lower workload (against simulated SM-2 and against what users really did); 84% to 90% of users do less work. Most of the others forgot a lot under SM-2 (about 75% retention), which FSRS could only match below Anki's 70% minimum target.
- **Same retention:** about the same work (1% to 2% more), and 1% to 5% more memorized.

So it is not "just lower retention". **Easy cards less, hard cards about the same:** at equal memorized, easy cards drop from 7.9 to 5.4 reviews per card per year, hard cards stay near 12.5 but are better remembered.

*[Image here: bar chart "Reviews per card per year by difficulty" — easy 7.9 → 5.4, medium 9.3 → 7.6, hard 12.8 → 12.5, SM-2 vs FSRS. Upload it as an image post or link it, since Reddit text posts can't show inline images.]*

SM-2's hidden targets are about 95% for easy cards and 82% for hard ones. Give FSRS those targets and it reproduces SM-2's memorized total with 4% to 7% fewer answers; SM-2 cannot do the reverse.

**RWKV** ([RWKV models in my Anki fork](https://github.com/JSchoreels/anki-rwkv)) predicts recall more accurately than FSRS-7, but its workload was not measured here.

Full write-up: [Substack link]
