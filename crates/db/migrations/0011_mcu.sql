-- Optional microcontroller link (emotion display, mecanum drive, arms).
--
-- Disabled by default: a robot with no controller attached must behave
-- exactly as it did before this existed, and opening a serial port that isn't
-- there would be a startup failure for no reason.
--
-- `mcu_mode`:
--   'off'       — no port opened, no commands generated (default)
--   'serial'    — real USB/UART link on `mcu_port` at `mcu_baud`
--   'simulated' — frames recorded in memory and shown in /config, so the
--                 whole path can be exercised before hardware exists
--
-- `mcu_motion_from_llm` lets the assistant choose gestures itself by emitting
-- a small command block alongside its reply. Off by default because it hands
-- physical actuators to a language model — see `orchestrator::mcu_intent`.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('mcu_mode', 'off'),
    ('mcu_port', ''),
    ('mcu_baud', '115200'),
    ('mcu_motion_from_llm', '0');
