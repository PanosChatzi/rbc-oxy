#!/usr/bin/env Rscript
# Generate golden reference CSV fixtures from the original R rbcOxy source
# (.references/erythrocyte-oxygen-metabolism/R/) and experimental study data
# (.references/erythrocyte_study_statistical_analyses/data/p50_data.csv).
#
# Uses pure base R (no external R packages required).

r_pkg_dir <- file.path(".references", "erythrocyte-oxygen-metabolism", "R")
study_csv <- file.path(
  ".references",
  "erythrocyte_study_statistical_analyses",
  "data",
  "p50_data.csv"
)
out_dir <- file.path("tests", "fixtures")

if (!dir.exists(r_pkg_dir)) {
  stop("Missing R reference repo at: ", r_pkg_dir)
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

source(file.path(r_pkg_dir, "model_hill.R"))
source(file.path(r_pkg_dir, "oxygen_saturation.R"))
source(file.path(r_pkg_dir, "oxygen_transport.R"))
source(file.path(r_pkg_dir, "rbc_flux.R"))

# ---------------------------------------------------------------------------
# 1. Golden fixture for Hill model (static & dynamic nH)
# ---------------------------------------------------------------------------
hill_grid <- expand.grid(
  po2 = c(0, 5, 10, 20, 26.8, 40, 60, 80, 100, 150),
  p50 = c(20.0, 26.8, 35.0),
  nhill_var = c(FALSE, TRUE),
  stringsAsFactors = FALSE
)

hill_grid$so2_rounded <- mapply(
  function(po2, p50, nv) hill_model(po2 = po2, p50 = p50, nhill.var = nv),
  hill_grid$po2,
  hill_grid$p50,
  hill_grid$nhill_var
)

write.csv(
  hill_grid,
  file = file.path(out_dir, "r_golden_hill.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------------------------
# 2. Golden fixture for Dash et al. (2016) model across physiological states
# ---------------------------------------------------------------------------
scenarios <- data.frame(
  scenario = c(
    "standard",
    "exercise_acidosis",
    "severe_acidosis",
    "respiratory_alkalosis",
    "hypothermia",
    "hyperthermia",
    "high_altitude",
    "standard_fixed_p50",
    "standard_fixed_k4",
    "exercise_fixed_k4"
  ),
  ph = c(7.40, 7.15, 7.05, 7.55, 7.40, 7.40, 7.45, 7.15, 7.40, 7.15),
  pco2 = c(40.0, 50.0, 30.0, 25.0, 40.0, 40.0, 32.0, 50.0, 40.0, 50.0),
  bpg_mm = c(4.65, 6.00, 5.50, 4.00, 4.65, 4.65, 7.20, 6.00, 4.65, 6.00),
  temp_c = c(37.0, 38.5, 37.0, 37.0, 33.0, 40.0, 37.0, 38.5, 37.0, 38.5),
  p50_var = c(TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, FALSE, TRUE, TRUE),
  k4_var = c(TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE, FALSE, FALSE),
  stringsAsFactors = FALSE
)

po2_levels <- c(0, 10, 26.8, 40, 60, 100)
dash_rows <- list()
row_idx <- 1L

for (i in seq_len(nrow(scenarios))) {
  sc <- scenarios[i, ]
  dpg_m <- sc$bpg_mm * 1e-3
  ph_rbc_val <- rbc_ph(sc$ph)
  p50_val <- model_p50(
    pH_blood = sc$ph,
    pco2 = sc$pco2,
    dpg_rbc = dpg_m,
    temp = sc$temp_c,
    is_blood_ph = TRUE
  )

  for (po2_val in po2_levels) {
    res <- model_oxy_dash(
      dpg_rbc = dpg_m,
      po2 = po2_val,
      pco2 = sc$pco2,
      ph = sc$ph,
      temp = sc$temp_c,
      p50.var = sc$p50_var,
      k4.var = sc$k4_var
    )

    dash_rows[[row_idx]] <- data.frame(
      scenario = sc$scenario,
      po2 = po2_val,
      ph = sc$ph,
      pco2 = sc$pco2,
      bpg_mm = sc$bpg_mm,
      temp_c = sc$temp_c,
      p50_var = sc$p50_var,
      k4_var = sc$k4_var,
      ph_rbc = ph_rbc_val,
      p50 = p50_val,
      n_hill = compute_nHill(po2_val),
      free_o2 = oxy_bl(po2 = po2_val, temp = sc$temp_c),
      free_co2 = co2_bl(pco2 = sc$pco2, temp = sc$temp_c),
      shbo2 = res$SHbO2,
      k4_prime = res$K4prime,
      k_hbo2 = res$KHbO2,
      stringsAsFactors = FALSE
    )
    row_idx <- row_idx + 1L
  }
}

dash_df <- do.call(rbind, dash_rows)
write.csv(
  dash_df,
  file = file.path(out_dir, "r_golden_dash.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------------------------
# 3. Golden fixture from real crossover study data (20 participants x 6 arms)
# ---------------------------------------------------------------------------
if (file.exists(study_csv)) {
  p50_data <- read.csv2(study_csv, stringsAsFactors = FALSE)
  arms <- data.frame(
    arm = c("con_rest", "con_pre", "con_post", "exp_rest", "exp_pre", "exp_post"),
    bpg_col = c(
      "bpg_con_rest", "bpg_con_pre", "bpg_con_post",
      "bpg_exp_rest", "bpg_exp_pre", "bpg_exp_post"
    ),
    ph_col = c(
      "pH_con_rest", "pH_con_pre", "pH_con_post",
      "pH_exp_rest", "pH_exp_pre", "pH_exp_post"
    ),
    temp_c = c(37.0, 37.0, 38.5, 37.0, 37.0, 38.5),
    stringsAsFactors = FALSE
  )

  study_rows <- list()
  s_idx <- 1L
  for (j in seq_len(nrow(arms))) {
    a <- arms[j, ]
    bpg_vec_m <- p50_data[[a$bpg_col]]
    ph_vec <- p50_data[[a$ph_col]]

    p50_blood_ph <- model_p50(
      pH_blood = ph_vec,
      pco2 = 40.0,
      dpg_rbc = bpg_vec_m,
      temp = a$temp_c,
      is_blood_ph = TRUE
    )
    p50_direct_ph <- model_p50(
      pH_blood = ph_vec,
      pco2 = 40.0,
      dpg_rbc = bpg_vec_m,
      temp = a$temp_c,
      is_blood_ph = FALSE
    )

    for (pid in seq_len(nrow(p50_data))) {
      study_rows[[s_idx]] <- data.frame(
        participant_id = pid,
        arm = a$arm,
        ph = ph_vec[pid],
        pco2 = 40.0,
        bpg_mm = bpg_vec_m[pid] * 1e3,
        temp_c = a$temp_c,
        p50_is_blood_ph_true = p50_blood_ph[pid],
        p50_is_blood_ph_false = p50_direct_ph[pid],
        stringsAsFactors = FALSE
      )
      s_idx <- s_idx + 1L
    }
  }

  study_df <- do.call(rbind, study_rows)
  write.csv(
    study_df,
    file = file.path(out_dir, "r_golden_study_p50.csv"),
    row.names = FALSE
  )

  # -------------------------------------------------------------------------
  # 4b. Golden fixture for study transport capacity (20 participants x 2 arms)
  # -------------------------------------------------------------------------
  tr_arms <- data.frame(
    arm = c("con", "exp"),
    hct_col = c("hct_con", "hct_exp"),
    hb_col = c("hb_con", "hb_exp"),
    stringsAsFactors = FALSE
  )
  study_tr_rows <- list()
  st_idx <- 1L
  for (j in seq_len(nrow(tr_arms))) {
    ta <- tr_arms[j, ]
    hct_vec <- p50_data[[ta$hct_col]]
    hb_g_l_vec <- p50_data[[ta$hb_col]]
    for (pid in seq_len(nrow(p50_data))) {
      dash_o2_val <- compute_oxygen_dash(
        po2 = 100.0,
        hct = hct_vec[pid],
        sat = 0.972,
        blood_hb = hb_g_l_vec[pid],
        temp = 37.0
      )
      study_tr_rows[[st_idx]] <- data.frame(
        participant_id = pid,
        arm = ta$arm,
        po2 = 100.0,
        sat = 0.972,
        hct = hct_vec[pid],
        hb_g_dl = hb_g_l_vec[pid] / 10.0,
        temp_c = 37.0,
        dash_o2 = dash_o2_val,
        stringsAsFactors = FALSE
      )
      st_idx <- st_idx + 1L
    }
  }
  study_tr_df <- do.call(rbind, study_tr_rows)
  write.csv(
    study_tr_df,
    file = file.path(out_dir, "r_golden_study_transport.csv"),
    row.names = FALSE
  )
}

# ---------------------------------------------------------------------------
# 4. Golden fixture for oxygen transport capacity (Dunn & Dash)
# ---------------------------------------------------------------------------
transport_scenarios <- data.frame(
  scenario = c(
    "rest_arterial",
    "rest_venous",
    "exercise_arterial",
    "exercise_venous",
    "anemia",
    "polycythemia",
    "hypothermia",
    "fever"
  ),
  po2 = c(100.0, 40.0, 95.0, 22.0, 100.0, 100.0, 100.0, 100.0),
  sat = c(0.972, 0.750, 0.960, 0.350, 0.972, 0.972, 0.980, 0.965),
  hb_g_dl = c(15.0, 15.0, 15.5, 15.5, 10.0, 18.0, 15.0, 15.0),
  hct = c(0.45, 0.45, 0.47, 0.47, 0.30, 0.54, 0.45, 0.45),
  temp_c = c(37.0, 37.0, 38.5, 38.5, 37.0, 37.0, 33.0, 40.0),
  co = c(5.0, 5.0, 20.0, 20.0, 6.5, 4.5, 4.0, 6.0),
  stringsAsFactors = FALSE
)

transport_scenarios$dunn_o2 <- mapply(
  function(hb, sat, po2) {
    compute_oxygen_capacity(bind = 1.39, hb = hb, sat = sat, po2 = po2)
  },
  transport_scenarios$hb_g_dl,
  transport_scenarios$sat,
  transport_scenarios$po2
)

transport_scenarios$dash_o2 <- mapply(
  function(po2, hct, sat, hb, temp) {
    compute_oxygen_dash(
      po2 = po2,
      hct = hct,
      sat = sat,
      blood_hb = hb * 10.0,
      temp = temp
    )
  },
  transport_scenarios$po2,
  transport_scenarios$hct,
  transport_scenarios$sat,
  transport_scenarios$hb_g_dl,
  transport_scenarios$temp_c
)

transport_scenarios$delivery_r <- mapply(
  function(co, o2) compute_oxygen_delivery(co = co, total.oxygen = o2),
  transport_scenarios$co,
  transport_scenarios$dash_o2
)

write.csv(
  transport_scenarios,
  file = file.path(out_dir, "r_golden_transport.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------------------------
# 5. Golden fixture for capillary transit time (Richardson 1993, 1994)
# ---------------------------------------------------------------------------
transit_grid <- expand.grid(
  cap_diameter = c(4.0, 5.0, 6.0, 8.0),
  cap_density = c(200.0, 350.0, 500.0),
  blood_flow_rate = c(0.01, 0.06416667, 0.15),
  tortuosity_constant = c(1.0, 1.2, 1.8),
  stringsAsFactors = FALSE
)

transit_grid$transit_time_s <- mapply(
  function(d, dens, flow, tort) {
    compute_transit_time(
      cap_diameter = d,
      cap_density = dens,
      blood_flow_rate = flow,
      tortuosity_constant = tort
    )
  },
  transit_grid$cap_diameter,
  transit_grid$cap_density,
  transit_grid$blood_flow_rate,
  transit_grid$tortuosity_constant
)

write.csv(
  transit_grid,
  file = file.path(out_dir, "r_golden_transit_time.csv"),
  row.names = FALSE
)

cat("Generated golden R fixtures in:", out_dir, "\n")
