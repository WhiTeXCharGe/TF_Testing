I added load_log.txt and trip_warnings.txt to the Azure upload in both api-controllers, and wrote the log guide: Timefold_LogFiles20261214.md.

What each log is for

File	Tells you	In Azure
hard_report.txt	why hard rules are still broken. Open this first	yes
score_progress.txt	how the score improved over time	yes
load_log.txt	what input was read, skipped or changed	yes
trip_warnings.txt	trip problems, such as a missing FI/FO	yes, when there are any
initial_score.txt	score before solving	no
stage1_score.txt	score after the first stage, rule by rule	no
final_score.txt	score of the result, rule by rule	no
solver_log.txt	run times and one total per rule	no
One upload rule for both new files: trip_warnings.txt only exists when there's a problem, and Azure's documentation doesn't say what happens when a listed file is missing. The shared rule also matches load_log.txt, so it always finds something. I haven't run it on Azure; after your first run, check that both files appear in output/<runId>/.
Correction: I called final_score.txt large earlier. On your data it's about 65 KB; load_log.txt is the bigger one, at about 700 KB.
Worth a look in your data: trip_warnings.txt from your stuck input has about 3,000 lines of Fixed tasks that clash with Fixed trips. They don't stop the solve, but the input may not be what you intend.
Small labelling bug: final_score.txt and stage1_score.txt say "pre-solve" at the top although they are results. I noted it in the guide and left the code as it is.
