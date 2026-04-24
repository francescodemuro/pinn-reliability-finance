
![Python](https://img.shields.io/badge/python-3.10-blue)
![Status](https://img.shields.io/badge/status-research-green)

# When Low PINN Loss Misleads: Reliability Diagnostics for Option Pricing PDEs

This repository contains the implementation and paper for a study on the **reliability of Physics-Informed Neural Networks (PINNs)** applied to option pricing.

We show that **low training loss does not necessarily imply accurate pricing**, and we propose a set of **a posteriori reliability diagnostics** to assess solution quality.

---

## 📌 Key Contributions

- Empirical evidence that **PINN loss can be misleading**
- Introduction of **a posteriori reliability indicators**
- Analysis of **residual–error alignment**
- A **Residual-Error Geometry perspective** linking PDE operators to approximation error
- A theoretical explanation for **structured error patterns** in option pricing PINNs

---

## 🧠 Main Insight

> The PDE residual is not an independent diagnostic —  
> it is the differential operator applied to the approximation error.

This explains why **residual heatmaps and error heatmaps exhibit similar geometric structures**, especially near the at-the-money region.

---

## 📊 Example Result

## 📊 Error Comparison

| Baseline | Improved |
|----------|----------|
| ![Baseline](paper/figures/baseline_error_heatmap.png) | ![Improved](paper/figures/improved_error_heatmap.png) |


