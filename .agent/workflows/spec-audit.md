---
description: Audit the code against every requirement in docs/SPEC.md
---
1. Read `docs/SPEC.md` and the checklist at its end.
2. For each EF, ENF and RG, find the code/test that implements it and mark it covered, partial or missing.
3. Output a table: ID | status | file/function | notes.
4. Fix the missing/partial items one by one, running `pytest` after each fix.
