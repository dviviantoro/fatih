-- How a turn starts, and whether the robot can be interrupted mid-sentence.
--
-- 'wake_word' (default) is the historical behaviour: the ONNX detector (plus
-- the fuzzy ASR-backup phrase) gates every turn. 'natural' drops that gate —
-- any speech VAD segments becomes a question, so you can just talk. Natural
-- mode is only sensible where the robot isn't exposed to background
-- conversation, since every utterance it hears becomes a turn.
--
-- `barge_in_enabled` lets the wake word interrupt playback. It is wake-word
-- gated rather than any-speech because this board has no acoustic echo
-- cancellation: with the mic live during playback, an energy/VAD trigger
-- would fire on the robot's own voice. The trained detector will not, because
-- the robot never says its own wake word.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('robot_mode', 'wake_word'),
    ('barge_in_enabled', '1');
