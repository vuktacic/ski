# Prime Agent with Python enabled

December 25, 2026 · PrimeIntellect/INTELLECT-4-free (non-ZDR)

For repeatable numerical tasks, put the input in a file and check the output file locally. In 12 matched bearing tasks, the agent wrote 12 correct files. Only 6 of the 12 corresponding default-effort chat replies could be parsed directly into the expected result. One reply shifted four intervals by one sample while retaining their correct angles.

## Small tasks

Six Android recordings supplied one case each for six tasks. We used fixes 55–95 (zero-based) for the longer windows. The tasks covered 16- and 41-fix bearing stretches, ranking local speed peaks, detecting injected timing defects, filtering by speed and bearing error, and finding block medians. Each trial got a fresh working directory, explicit instructions to use Python, and a 75-second limit. The agent used its Python tool in all scored runs below.

| Trial | Directly usable | Correct array present | Median seconds |
|---|---:|---:|---:|
| Default effort, all chat tasks | 26/36 | 35/36 | 3.25 |
| Default effort, bearing and peak subset | 12/18 | 17/18 | 23.4 |
| Low effort, same subset | 8/18 | 18/18 | 11.1 |
| Default effort, bearing files | 12/12 | 12/12 | 27.2 |

The second row is part of the first. The file trials used the same bearing windows. Direct success required a JSON array matching the local reference, including order and indices. The looser score counts an exact answer embedded in prose, Markdown or a wrapper object. It relies on knowing the answer in advance. Two initial file trials lost their scores because the runner assumed the last event contained messages. The table uses reruns after changing the runner to inspect the file first. Earlier exploratory prompts are excluded.

## Code generation

The first Python function passed three real windows and ten hand-picked cases. It failed 217 of 1,000 randomized cases biased toward zero, 20° and 180° changes. For example, it returned +180° for [256.1, 76.1]. Both repair prompts timed out at 65 seconds. With a 180-second allowance, one prompt supplied the failing example and the other requested integer hundredths. Both produced functions that passed all 1,013 checks after extracting the code from Markdown. They took 104 and 120 seconds.

## Full recordings

The input files contained only elapsed milliseconds and bearings rounded to hundredths. Consecutive changes in the same direction formed a stretch. Zero or an interval outside 800–1200 ms broke it. The reference retained absolute net changes of at least 20° and used the range [−180°, 180°). Two local implementations agreed. These are rule-based measurements, not independently labeled ski turns.

Four of six recordings matched on the first attempt with a 105-second limit. The fifth timed out and matched on retry in 81 seconds. The sixth produced 50 of 60 expected stretches. A fresh retry with a 180-second allowance took 137 seconds and returned 57 stretches, including two with incorrect endpoints. Both attempts exited successfully and produced valid JSON. Checking syntax alone would have accepted both.

All recorded cost fields were zero. The timeout did not provide complete usage data. These are small samples with one run per condition and selected retries. Use saved, locally tested code for repeated calculations and validate any newly generated output against known cases.
