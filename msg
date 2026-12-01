Summary, Mon 11/23 to Mon 11/30
Date	What we did	Status
11/24	2-2-3, bars with text in the first cell only: blank cells of the same colour now count as the same task (2,194 cells on your real SU_Others)	Committed
11/25	Exe build: one command, python build_exe.py, builds both 01_StartSchedule and 02_UpdateSchedule	Committed; the build was changed again on 11/27
11/25	Japanese UI: the window, messages and errors of 01 are now in Japanese	Committed
11/26	Git ignore: build output, week folders, logs and dated data folders are ignored; the old dist folder is out of git	Committed
11/27	FI bug (2-2-3): Timefold assigned w100 on an FI day. Painted cells after an FI are now booked as FI（記載なし）	Committed
11/27	FI bug (Timefold): one-day Fixed trips are now enforced	Not committed or tested
11/30	New 製番リスト: the region column is read whether it is named Region or エリア	Committed
11/30	API controller: it runs with only the EnvConfig and Schedule files, using the solver's default time limits	Checked in the code only
