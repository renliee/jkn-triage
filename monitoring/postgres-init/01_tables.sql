CREATE TABLE IF NOT EXISTS monitoring_weekly (
    week_start TEXT,
    n_reviews BIGINT,
    mean_confidence DOUBLE PRECISION,
    low_conf_share DOUBLE PRECISION,
    share_1_2_star DOUBLE PRECISION,
    oov_rate DOUBLE PRECISION,
    oov_rate_ref DOUBLE PRECISION,
    psi_4w DOUBLE PRECISION,
    n_akun_login BIGINT,
    n_error_teknis BIGINT,
    n_layanan BIGINT,
    n_keluhan_umum BIGINT,
    n_bukan_keluhan BIGINT,
    spikes TEXT,
    spike_alert BOOLEAN,
    drift_alert BOOLEAN
);

CREATE TABLE IF NOT EXISTS urgency_ranking (
    week_start TEXT,
    category TEXT,
    this_week BIGINT,
    last_week BIGINT,
    affected_users BIGINT,
    growth DOUBLE PRECISION,
    urgency DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS rising_terms (
    week_start TEXT,
    term TEXT,
    n_this_week BIGINT,
    share_this_week DOUBLE PRECISION,
    share_ref DOUBLE PRECISION,
    lift DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS monitoring_monthly (
    date TEXT,
    reason TEXT,
    n_new_labels BIGINT,
    macro_f1_on_new DOUBLE PRECISION,
    retrain_threshold DOUBLE PRECISION,
    retrained BOOLEAN,
    promoted BOOLEAN
);

CREATE TABLE IF NOT EXISTS replay_weekly (
    week_start TEXT,
    n_reviews BIGINT,
    mean_confidence DOUBLE PRECISION,
    low_conf_share DOUBLE PRECISION,
    share_1_2_star DOUBLE PRECISION,
    oov_rate DOUBLE PRECISION,
    oov_rate_ref DOUBLE PRECISION,
    psi_4w DOUBLE PRECISION,
    n_akun_login BIGINT,
    n_error_teknis BIGINT,
    n_layanan BIGINT,
    n_keluhan_umum BIGINT,
    n_bukan_keluhan BIGINT,
    spikes TEXT,
    spike_alert BOOLEAN,
    drift_alert BOOLEAN
);

CREATE TABLE IF NOT EXISTS replay_urgency (
    week_start TEXT,
    category TEXT,
    this_week BIGINT,
    last_week BIGINT,
    affected_users BIGINT,
    growth DOUBLE PRECISION,
    urgency DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS replay_terms (
    week_start TEXT,
    term TEXT,
    n_this_week BIGINT,
    share_this_week DOUBLE PRECISION,
    share_ref DOUBLE PRECISION,
    lift DOUBLE PRECISION
);
