-- `memory_budget_percent` now means "share of the memory actually free",
-- not "share of total RAM".
--
-- As introduced in 0024 it was a percentage of the board's 7.4GB, which
-- ignored everything else running. Measured on this machine, other processes
-- held ~1.2GB — so the 85% ceiling evaluated to 6,476MB against a pool of only
-- 6,385MB the robot could actually reach. A limit above the amount of memory
-- that exists approves anything, and it did: a qwen2.5-3b + large-v3-turbo
-- combination was reported as "fits with 99MB to spare" and then failed its
-- CUDA allocation at startup, silently dropping transcription to the CPU.
--
-- Under the corrected meaning the same percentage is a much harder limit, so
-- the default moves to 100 — the estimate itself already carries roughly 10%
-- of conservatism while models are cold, and that padding is the margin.
-- Stacking another 15% on top would reject combinations that demonstrably run.
--
-- Guarded on the 0024 default so a deployment that has already chosen a
-- deliberate value keeps it.
UPDATE app_config
SET value = '100'
WHERE key = 'memory_budget_percent' AND value = '85';
