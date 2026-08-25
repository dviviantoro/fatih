-- End-of-utterance timing, moved out of hardcoded constants and into config.
--
-- `vad_trailing_silence_ms` is how much continuous silence must follow speech
-- before the robot decides you have finished talking. It is pure dead air on
-- every single turn: nothing downstream — not transcription, not retrieval,
-- not generation — can begin until it elapses, so it sets the floor on how
-- quickly the robot can possibly answer.
--
-- Lowered from the previous hardcoded 600ms to 350ms. 600ms was well past the
-- ~200-300ms gap that reads as a natural conversational turn, and the whole
-- wait was also being handed to whisper as audio to transcribe (the segmenter
-- now trims it — see `vad::trim_trailing_silence`). Set it higher if the robot
-- starts cutting you off when you pause mid-sentence to think; lower if
-- replies still feel like they lag.
--
-- `vad_min_speech_ms` is the minimum accumulated speech before silence is
-- allowed to end an utterance, which is what stops a single stray frame (a
-- cough, a door) from being treated as a question. Unchanged at 200ms;
-- exposed alongside it because the two are only meaningful together.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('vad_trailing_silence_ms', '350'),
    ('vad_min_speech_ms', '200');
