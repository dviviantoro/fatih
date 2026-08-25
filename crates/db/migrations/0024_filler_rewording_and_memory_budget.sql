-- Three changes that all come from using the thing and finding it wrong.
--
-- 1. Drop the three fillers that promise a *search*.
--
--    "Saya lihat dulu" / "Coba saya cek" / "Saya cari dulu" all say the robot
--    is going to go and look something up. That reads as an excuse for a long
--    wait rather than an acknowledgement, and it is the first thing the robot
--    says in a turn — before it has any idea whether the answer will take
--    300ms or three seconds. The replacements are pure acknowledgements
--    ("alright", "one moment"), which stay true either way.
--
--    Re-measured in this robot's own voice (F4, id, speed 1.00), and the new
--    set is *tighter* than the one it replaces — 0.53-0.70s against
--    0.53-0.81s:
--
--        Baiklah        0.53s     Sebentar dulu   0.67s
--        Oke baik       0.56s     Hmm baiklah     0.68s
--        Sebentar       0.57s     Iya sebentar    0.69s
--        Bentar ya      0.61s     Baik sebentar   0.70s
--        Oke tunggu     0.61s
--        Sebentar ya    0.63s
--
--    Measured and rejected as outliers: "Baik" (0.33s) and "Sebentar ya kak"
--    (0.87s).
--
--    Applied with a WHERE guard on the exact 0023 default, so a deployment
--    that has since edited its own list keeps it. `INSERT OR IGNORE` cannot
--    do this — the row already exists, so it would silently do nothing.
--
-- 2. `rag_idle_unload_seconds`. The embedding model already loaded lazily, but
--    a single knowledge question then pinned ~450MB (plus the CUDA execution
--    provider's context) for the rest of the process's life. Now it is dropped
--    again after this long unused and reloaded on the next query. 0 disables
--    eviction and restores the old keep-forever behaviour.
--
-- 3. `memory_budget_percent`. The Memory tab treats this share of the pool as
--    the ceiling rather than 100%: the last few hundred MB on this board are
--    not usable in practice — a GPU allocation that cannot be satisfied does
--    not fail, it silently lands the stage on the CPU, and TTS pays 12x for
--    that. 85% of 7.4GB leaves ~1.1GB of slack.
UPDATE app_config
SET value = 'Baiklah
Oke baik
Sebentar
Bentar ya
Oke tunggu
Sebentar ya
Sebentar dulu
Hmm baiklah
Iya sebentar
Baik sebentar'
WHERE key = 'backchannel_phrases'
  AND value = 'Baiklah
Sebentar
Bentar ya
Sebentar ya
Mmm sebentar
Saya lihat dulu
Coba saya cek
Oke sebentar
Tunggu sebentar
Saya cari dulu';

INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('rag_idle_unload_seconds', '180'),
    ('memory_budget_percent', '85');
