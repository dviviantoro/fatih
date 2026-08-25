-- A short filler played while retrieval and prefill run.
--
-- The wake acknowledgement ("Yes bos!") fires when the robot *wakes*, before
-- the question is even asked — so the silence between the user finishing and
-- the robot answering is unfilled. Real voice assistants cover that gap with a
-- backchannel ("mm, let me check"), which does not make the answer arrive
-- sooner but removes the sense of waiting, which is the actual goal.
--
-- Enabled only for knowledge-base turns, where the wait is real: firing on
-- every quick reply would turn it into a tic.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('backchannel_enabled', '1'),
    ('backchannel_phrase', 'Sebentar ya');
