-- 008_grounding.sql - grounded-harness runs (schema v8, additive).
-- A grounding run sends an encoded clip, not sampled frames, so it does not fit verification_runs
-- (which requires eight frame samples). Each row keeps the clip span, the harness specification and
-- the full response: both model replies, their parsed forms, the decision and any rescue check id.
CREATE TABLE IF NOT EXISTS grounding_runs (
    id uuid PRIMARY KEY,
    recording_id uuid NOT NULL REFERENCES recordings (id),
    query text NOT NULL,
    start_seconds double precision NOT NULL,
    end_seconds double precision NOT NULL,
    spec jsonb NOT NULL,
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (start_seconds >= 0 AND end_seconds > start_seconds)
);
CREATE INDEX IF NOT EXISTS grounding_runs_recording_created ON grounding_runs (recording_id, created_at);
