/* Interactive visualizations for Classification of Mortgage Approval Outcomes
   All numerical values strictly match the IT 462 EDA Report (Group B14, Dec 2026). */

document.addEventListener("DOMContentLoaded", () => {
  if (typeof Chart !== "undefined") {
    Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    Chart.defaults.color = "#475569";
  }

  initMissingnessChart();
  initDtiCliffChart();
  initVifChart();
  initImportanceChart();
  initSubgroupChart();
  initModelChart();
  initCodeTabs();
  initCopyResume();
});

const PALETTE = {
  terracotta: "#b9381f",
  coral: "#e06d53",
  amber: "#d97706",
  teal: "#0f766e",
  navy: "#1e293b",
  slate: "#64748b",
  blue: "#2563eb",
  purple: "#7c3aed"
};

/* 1. Missingness Breakdown (Table 2.5, N = 52,558) */
function initMissingnessChart() {
  const ctx = document.getElementById("missingnessChart");
  if (!ctx || typeof Chart === "undefined") return;

  new Chart(ctx, {
    type: "bar",
    data: {
      labels: [
        "debt_to_income_ratio",
        "loan_to_value_ratio (CLTV)",
        "property_value",
        "loan_term",
        "income",
        "conforming_loan_limit"
      ],
      datasets: [
        {
          label: "Statutorily Exempt (EGRRCPA §104a)",
          data: [3.76, 3.76, 3.76, 3.76, 0.0, 0.0],
          backgroundColor: PALETTE.terracotta,
          borderRadius: 4
        },
        {
          label: "Not Applicable under HMDA (NA)",
          data: [1.66, 1.12, 0.42, 0.14, 1.48, 0.13],
          backgroundColor: "#3b82f6",
          borderRadius: 4
        }
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          stacked: true,
          max: 6.5,
          title: { display: true, text: "Unobserved Rate (% of N = 52,558)" },
          grid: { color: "#e2e8f0" }
        },
        y: {
          stacked: true,
          grid: { display: false }
        }
      },
      plugins: {
        tooltip: {
          callbacks: {
            afterBody: (items) => {
              const totals = ["5.42% (2,849)", "4.88% (2,566)", "4.18% (2,195)", "3.89% (2,047)", "1.48% (779)", "0.13% (68)"];
              return `Total Unobserved: ${totals[items[0].dataIndex]}`;
            }
          }
        }
      }
    }
  });
}

/* 2. DTI Approval Cliff (Figure 3.6d & Section 3.2.2) */
function initDtiCliffChart() {
  const ctx = document.getElementById("dtiCliffChart");
  if (!ctx || typeof Chart === "undefined") return;

  new Chart(ctx, {
    type: "bar",
    data: {
      labels: [
        "<30% (Low)",
        "30%–<36% (Prime)",
        "36%–43% (Standard)",
        "44%–50% (Stretched)",
        "50%–60% (High)",
        ">60% (Severe)"
      ],
      datasets: [
        {
          label: "Observed Approval Rate (%)",
          data: [94.4, 95.6, 95.2, 94.2, 78.23, 13.61],
          backgroundColor: [
            PALETTE.teal,
            PALETTE.teal,
            PALETTE.teal,
            "#0d9488",
            PALETTE.amber,
            PALETTE.terracotta
          ],
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0,
          max: 105,
          title: { display: true, text: "Approval Rate (%)" },
          grid: { color: "#e2e8f0" }
        },
        x: {
          grid: { display: false }
        }
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => `Approval Rate: ${ctx.parsed.y}%`
          }
        }
      }
    }
  });
}

/* 3. VIF Comparison Before vs After Log Transform (Table 4.4) */
function initVifChart() {
  const ctx = document.getElementById("vifChart");
  if (!ctx || typeof Chart === "undefined") return;

  new Chart(ctx, {
    type: "bar",
    data: {
      labels: [
        "tract_owner_occupied_units*",
        "property_value_imputed",
        "loan_amount_num",
        "tract_population",
        "tract_1_to_4_family_homes*",
        "tract_minority_pop_pct",
        "tract_to_msa_income_pct",
        "income_imputed",
        "loan_to_value_ratio (CLTV)",
        "ffiec_msa_median_income",
        "dti_numeric",
        "loan_term_imputed"
      ],
      datasets: [
        {
          label: "VIF (Raw Scale)",
          data: [6.51, 5.30, 4.99, 3.71, 3.00, 2.33, 2.01, 1.64, 1.63, 1.25, 1.19, 1.11],
          backgroundColor: "#93c5fd",
          borderRadius: 4
        },
        {
          label: "VIF (Log-Transformed Financial Scale)",
          data: [6.50, 3.56, 2.81, 3.71, 3.01, 2.33, 2.04, 1.90, 1.46, 1.41, 1.28, 1.45],
          backgroundColor: PALETTE.navy,
          borderRadius: 4
        }
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          max: 7.5,
          title: { display: true, text: "Variance Inflation Factor (Screening Threshold = 5.0)" },
          grid: { color: "#e2e8f0" }
        },
        y: {
          grid: { display: false }
        }
      }
    }
  });
}

/* 4. Feature Importance Ranking (Tables 4.6 & 4.7) */
const IMPORTANCE_DATA = {
  rf: {
    label: "Random Forest Gini Importance (% Share, Training N = 42,046)",
    unit: "%",
    items: [
      { name: "dti_numeric", val: 17.14, type: "num" },
      { name: "dti_gt_60", val: 8.86, type: "num" },
      { name: "income_log", val: 7.69, type: "num" },
      { name: "loan_amount_log", val: 6.39, type: "num" },
      { name: "tract_minority_population_percent", val: 5.64, type: "num" },
      { name: "property_value_log", val: 5.49, type: "num" },
      { name: "tract_to_msa_income_percentage", val: 5.41, type: "num" },
      { name: "loan_to_value_ratio_imputed", val: 5.39, type: "num" },
      { name: "tract_population", val: 5.04, type: "num" },
      { name: "derived_loan_product_type", val: 4.34, type: "cat" },
      { name: "derived_race", val: 3.56, type: "cat" },
      { name: "dti_50_60", val: 3.26, type: "num" },
      { name: "applicant_credit_score_type", val: 2.66, type: "cat" },
      { name: "lien_status", val: 2.60, type: "cat" },
      { name: "ffiec_msa_md_median_family_income", val: 2.53, type: "num" }
    ]
  },
  mi: {
    label: "Mutual Information I(X; Y) in Nats (Training N = 42,046)",
    unit: " nats",
    items: [
      { name: "dti_numeric", val: 0.0576, type: "num" },
      { name: "dti_gt_60", val: 0.0446, type: "num" },
      { name: "tract_population", val: 0.0270, type: "num" },
      { name: "loan_to_value_ratio_imputed", val: 0.0149, type: "num" },
      { name: "income_log", val: 0.0146, type: "num" },
      { name: "derived_loan_product_type", val: 0.0126, type: "cat" },
      { name: "lien_status", val: 0.0105, type: "cat" },
      { name: "tract_minority_population_percent", val: 0.0088, type: "num" },
      { name: "loan_term_imputed", val: 0.0087, type: "num" },
      { name: "applicant_credit_score_type", val: 0.0079, type: "cat" },
      { name: "dti_50_60", val: 0.0066, type: "num" },
      { name: "loan_amount_log", val: 0.0062, type: "num" },
      { name: "derived_race", val: 0.0058, type: "cat" },
      { name: "ffiec_msa_md_median_family_income", val: 0.0048, type: "num" },
      { name: "tract_to_msa_income_percentage", val: 0.0046, type: "num" }
    ]
  }
};

let importanceChartInstance = null;

function initImportanceChart() {
  const ctx = document.getElementById("importanceChart");
  if (!ctx || typeof Chart === "undefined") return;

  const render = (mode) => {
    const dataset = IMPORTANCE_DATA[mode];
    const labels = dataset.items.map((d) => d.name);
    const values = dataset.items.map((d) => d.val);
    const colors = dataset.items.map((d) =>
      d.type === "num" ? (mode === "rf" ? PALETTE.navy : PALETTE.teal) : PALETTE.amber
    );

    if (importanceChartInstance) importanceChartInstance.destroy();
    importanceChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: dataset.label,
            data: values,
            backgroundColor: colors,
            borderRadius: 4
          }
        ]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            beginAtZero: true,
            title: { display: true, text: dataset.label },
            grid: { color: "#e2e8f0" }
          },
          y: { grid: { display: false } }
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (c) => `${c.parsed.x}${dataset.unit}`
            }
          }
        }
      }
    });
  };

  render("rf");
  document.querySelectorAll("[data-imp-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-imp-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      render(btn.getAttribute("data-imp-tab"));
    });
  });
}

/* 5. Subgroup Approval & RF Selection Rates (Table 5.4, Test N = 10,512) */
const SUBGROUP_DATA = {
  race: [
    { group: "White (ref.)", n: 6267, obs: 93.23, sel: 98.07, air: "1.0000" },
    { group: "Joint", n: 361, obs: 96.68, sel: 98.34, air: "1.0027" },
    { group: "Asian", n: 1299, obs: 89.38, sel: 95.84, air: "0.9773" },
    { group: "Race Not Available", n: 1662, obs: 89.11, sel: 96.81, air: "0.9872" },
    { group: "2+ Minority Races", n: 27, obs: 85.19, sel: 92.59, air: "0.9442" },
    { group: "Black / African American", n: 848, obs: 83.37, sel: 92.81, air: "0.9463" },
    { group: "AIAN", n: 30, obs: 83.33, sel: 96.67, air: "0.9857" },
    { group: "NHPI", n: 13, obs: 69.23, sel: 84.62, air: "0.8628" }
  ],
  ethnicity: [
    { group: "Not Hispanic or Latino (ref.)", n: 7562, obs: 92.61, sel: 97.62, air: "1.0000" },
    { group: "Joint", n: 312, obs: 92.63, sel: 97.76, air: "1.0014" },
    { group: "Not Available", n: 1424, obs: 88.76, sel: 96.84, air: "0.9920" },
    { group: "Hispanic or Latino", n: 1210, obs: 86.12, sel: 94.46, air: "0.9677" }
  ],
  sex: [
    { group: "Male (ref.)", n: 3228, obs: 89.16, sel: 95.82, air: "1.0000" },
    { group: "Female", n: 2160, obs: 89.68, sel: 96.57, air: "1.0079" },
    { group: "Joint", n: 4525, obs: 94.12, sel: 98.32, air: "1.0261" },
    { group: "Sex Not Available", n: 599, obs: 87.81, sel: 97.33, air: "1.0158" }
  ],
  age: [
    { group: "25–34 (ref.)", n: 4365, obs: 92.62, sel: 98.05, air: "1.0000" },
    { group: "35–44", n: 3991, obs: 91.33, sel: 97.04, air: "0.9897" },
    { group: "45–54", n: 2156, obs: 88.68, sel: 95.45, air: "0.9735" }
  ]
};

let subgroupChartInstance = null;

function initSubgroupChart() {
  const ctx = document.getElementById("subgroupChart");
  if (!ctx || typeof Chart === "undefined") return;

  const render = (dim) => {
    const rows = SUBGROUP_DATA[dim];
    if (subgroupChartInstance) subgroupChartInstance.destroy();
    subgroupChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: rows.map((r) => `${r.group} (n=${r.n})`),
        datasets: [
          {
            label: "Observed Approval Rate (%)",
            data: rows.map((r) => r.obs),
            backgroundColor: PALETTE.slate,
            borderRadius: 4
          },
          {
            label: "RF Model Selection Rate (%)",
            data: rows.map((r) => r.sel),
            backgroundColor: PALETTE.teal,
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 60,
            max: 102,
            title: { display: true, text: "Rate (%)" },
            grid: { color: "#e2e8f0" }
          },
          x: { grid: { display: false } }
        },
        plugins: {
          tooltip: {
            callbacks: {
              afterBody: (items) => {
                const row = rows[items[0].dataIndex];
                return `Adverse Impact Ratio (AIR): ${row.air}`;
              }
            }
          }
        }
      }
    });
  };

  render("race");
  document.querySelectorAll("[data-sub-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-sub-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      render(btn.getAttribute("data-sub-tab"));
    });
  });
}

/* 6. Model Evaluation Chart (Table 5.3) */
const MODEL_METRICS = {
  labels: [
    "LogReg (Default)",
    "LogReg (Weighted)",
    "RF (Default)",
    "RF (Weighted)",
    "SMOTE + RF",
    "XGBoost"
  ],
  overall: {
    datasets: [
      { label: "ROC-AUC", data: [0.7808, 0.7908, 0.8170, 0.8151, 0.8142, 0.8162], backgroundColor: PALETTE.navy, borderRadius: 4 },
      { label: "Macro-F1", data: [0.6799, 0.6206, 0.6899, 0.7243, 0.7005, 0.7302], backgroundColor: PALETTE.teal, borderRadius: 4 },
      { label: "Denial PR-AUC", data: [0.4575, 0.4446, 0.5148, 0.5032, 0.5112, 0.5287], backgroundColor: PALETTE.terracotta, borderRadius: 4 }
    ]
  },
  denial: {
    datasets: [
      { label: "Denial Precision", data: [0.7954, 0.2500, 0.8372, 0.5527, 0.8212, 0.7956], backgroundColor: "#3b82f6", borderRadius: 4 },
      { label: "Denial Recall", data: [0.2643, 0.6064, 0.2763, 0.4430, 0.2971, 0.3586], backgroundColor: PALETTE.amber, borderRadius: 4 },
      { label: "Denial F1", data: [0.3967, 0.3540, 0.4155, 0.4918, 0.4364, 0.4943], backgroundColor: PALETTE.terracotta, borderRadius: 4 }
    ]
  }
};

let modelChartInstance = null;

function initModelChart() {
  const ctx = document.getElementById("modelChart");
  if (!ctx || typeof Chart === "undefined") return;

  const render = (view) => {
    if (modelChartInstance) modelChartInstance.destroy();
    modelChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: MODEL_METRICS.labels,
        datasets: MODEL_METRICS[view].datasets
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 0,
            max: 1.0,
            title: { display: true, text: "Score (0.0 – 1.0)" },
            grid: { color: "#e2e8f0" }
          },
          x: { grid: { display: false } }
        }
      }
    });
  };

  render("overall");
  document.querySelectorAll("[data-model-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-model-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      render(btn.getAttribute("data-model-tab"));
    });
  });
}

/* 7. Reconstructed Code Tabs */
function initCodeTabs() {
  const tabs = document.querySelectorAll("[data-code-tab]");
  const panels = document.querySelectorAll("[data-code-panel]");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-code-tab");
      tabs.forEach((t) => t.classList.remove("active"));
      panels.forEach((p) => {
        p.style.display = p.getAttribute("data-code-panel") === target ? "block" : "none";
      });
      tab.classList.add("active");
    });
  });
}

/* 8. Copy Resume Bullets */
function initCopyResume() {
  const btn = document.getElementById("copyResumeBtn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    const items = Array.from(document.querySelectorAll("#resumeBullets li"))
      .map((li) => "• " + li.textContent.trim())
      .join("\n");
    try {
      await navigator.clipboard.writeText(items);
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = orig; }, 1800);
    } catch {
      btn.textContent = "Select & copy manually";
    }
  });
}
