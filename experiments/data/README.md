# Data for Experiment 11

`household_hourly.csv` is derived from the UCI Machine Learning Repository data set
"Individual household electric power consumption" by Georges Hebrail and Alice Berard
(doi:10.24432/C58K54), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

Change made: `Global_active_power` (kW, one reading per minute) was averaged over each clock hour.
An hour with any missing minute is left empty. To regenerate it, run
`python prep_household.py household.zip` on the original zip; the script checks the zip's sha256.
