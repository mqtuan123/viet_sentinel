CREATE TABLE IF NOT EXISTS prediction_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    request_type TEXT NOT NULL
        CHECK(request_type IN ('single', 'batch')),

    item_count INTEGER NOT NULL,

    inference_time_ms REAL NOT NULL,

    request_latency_ms REAL NOT NULL,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    request_id INTEGER NOT NULL,

    text TEXT NOT NULL,

    label TEXT NOT NULL,

    confidence REAL NOT NULL,

    probabilities TEXT NOT NULL,

    FOREIGN KEY (request_id)
        REFERENCES prediction_requests(id)
        ON DELETE CASCADE
);


CREATE INDEX IF NOT EXISTS idx_predictions_label
ON predictions(label);


CREATE INDEX IF NOT EXISTS idx_predictions_request_id
ON predictions(request_id);


CREATE INDEX IF NOT EXISTS idx_requests_created_at
ON prediction_requests(created_at);
