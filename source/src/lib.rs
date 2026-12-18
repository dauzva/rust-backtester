//! | module        | what                                                                               |
//! |---------------|------------------------------------------------------------------------------------|
//! | `settings`    | settings.ini, costs.csv and the command-line overrides                              |
//! | `markets`     | finds the data files, loads each market, decides which can be traded                |
//! | `portfolio`   | runs every strategy on every market and combines the results                        |
//! | `output`      | CSV files and the HTML report                                                        |
//! | `local_quant` | translates the Python strategy files; pandas-exact indicators; sizing               |
//! | `engine`      | execution: fills, positions, stops and targets, accounting                          |
//! | `harness`     | one detailed run, or a sweep of a parameter grid                                     |
//! | `strategy`, `data`, `numeric`, `time` | the strategy interface, bars, sums and Sharpe, dates        |

// `x == x` / `x != x` are NaN tests
#![allow(clippy::eq_op)]

pub mod data;
pub mod engine;
pub mod harness;
pub mod local_quant;
pub mod markets;
pub mod numeric;
pub mod output;
pub mod portfolio;
pub mod settings;
pub mod strategy;
pub mod time;
