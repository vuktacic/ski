PRAGMA foreign_keys=ON;
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE runs(
 run_id TEXT PRIMARY KEY,source TEXT NOT NULL,session_id TEXT NOT NULL,run_number INTEGER NOT NULL,
 day TEXT NOT NULL,resort TEXT,split TEXT NOT NULL,time_basis TEXT NOT NULL,source_count INTEGER NOT NULL,
 UNIQUE(source,session_id,run_number));
CREATE TABLE fixes(
 run_id TEXT REFERENCES runs, seq INTEGER, time_s REAL NOT NULL, observed INTEGER NOT NULL,
 source_index INTEGER,left_index INTEGER,right_index INTEGER,
 lat REAL NOT NULL,lon REAL NOT NULL,altitude_m REAL,speed_mps REAL NOT NULL,bearing_deg REAL NOT NULL,
 east_mps REAL,north_mps REAL,heading_risk_deg REAL,model TEXT,raw_json TEXT,
 PRIMARY KEY(run_id,seq),UNIQUE(run_id,source_index),
 FOREIGN KEY(run_id,left_index) REFERENCES fixes(run_id,source_index) DEFERRABLE INITIALLY DEFERRED,
 FOREIGN KEY(run_id,right_index) REFERENCES fixes(run_id,source_index) DEFERRABLE INITIALLY DEFERRED,
 CHECK ((observed=1 AND source_index IS NOT NULL AND raw_json IS NOT NULL AND model IS NULL AND left_index IS NULL AND right_index IS NULL)
 OR (observed=0 AND source_index IS NULL AND raw_json IS NULL AND left_index IS NOT NULL AND right_index IS NOT NULL AND right_index=left_index+1 AND model IS NOT NULL AND altitude_m IS NULL AND heading_risk_deg IS NOT NULL)));
CREATE INDEX track_time ON fixes(run_id,time_s,seq);
CREATE VIEW observations AS SELECT * FROM fixes WHERE observed=1;
CREATE TABLE intervals(
 run_id TEXT,left_index INTEGER,right_index INTEGER,dt_s REAL NOT NULL,status TEXT NOT NULL,inserted INTEGER NOT NULL,
 PRIMARY KEY(run_id,left_index),CHECK(right_index=left_index+1),
 FOREIGN KEY(run_id,left_index) REFERENCES fixes(run_id,source_index),
 FOREIGN KEY(run_id,right_index) REFERENCES fixes(run_id,source_index));
