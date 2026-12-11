# STAT 226 Final Consulting Project -- Sean Le
#
# Question: Can a company's financial profile tell us its sector,
# do companies naturally group into sectors (or something else),
# and which sectors earned the best risk-adjusted (Sharpe) returns?
#
# Data (both from Kaggle):
#   1. "S&P 500 Companies with Financial Information" (Payton Fisher),
#       financials.csv, one row per company (a snapshot, ~early 2018)
#   2. "S&P 500 stock data" (Cam Nugent),
#       all_stocks_5yr.csv, daily prices Feb 2013 - Feb 2018

library(tidyverse)

# set a seed now so it is reproducible

set.seed(226)

# 1. Bring in financials.csv

fin <- read.csv(file=file.choose())
head(fin,10)
glimpse(fin)
summary(fin)

# how many companies per sector?

breakdown1 <- fin |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown1

# Telecommunication Services only has 3 companies,
# too few to train or test a classifier on, so we will drop it

fin <- fin |>
  filter(Sector != "Telecommunication Services")

breakdown2 <- fin |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown2

# Data quirk #1: the 52-week Low and High columns are
# swapped in the source file. Check: the low should
# never be bigger than the high

sum(fin$X52.Week.Low > fin$X52.Week.High)

# We swap the names back

fin <- fin |>
  rename(wk52_high = X52.Week.Low,
         wk52_low  = X52.Week.High)

# Data quirk #2: EBITDA = 0 for many companies, 
# so we leave it out of the predictors, 
# SEC Fillings is also not needed

fin <- fin |>
  select(-EBITDA, -SEC.Filings)

# Data quirk #3: P/E is negative for money-losing
# companies and huge when earnings are near zero.
# Earnings yield (E/P = EPS / Price) has the same
# information but behaves much better, so we use it

sum(fin$Price.Earnings < 0, na.rm = TRUE)
sum(fin$Price.Earnings > 100, na.rm = TRUE)

# a small helper function to "trim" extreme values:
# anything below the 1st percentile or above the
# 99th percentile gets pulled in to that percentile

trim <- function(x, p = 0.01) {
  q <- quantile(x, c(p, 1 - p), na.rm = TRUE)
  pmin(pmax(x, q[1]), q[2])
}

# build the predictor variables
#   earn_yield : earnings yield, in %
#   div_yield  : dividend yield, in %
#   log_mktcap : log10 of market cap (sizes range from
#                billions to ~900 billion, so we log it)
#   log_ps     : log of price / sales
#   log_pb     : log of price / book
#   range52    : 52-week range as a % of the 52-week high
#                (a rough measure of how volatile the stock is)

stocks <- fin |>
  mutate(earn_yield = trim(Earnings.Share / Price * 100),
         div_yield  = trim(Dividend.Yield),
         log_mktcap = log10(Market.Cap),
         log_ps     = log(Price.Sales),
         log_pb     = trim(log(Price.Book)),
         range52    = trim((wk52_high - wk52_low) / wk52_high * 100),
         Sector     = factor(Sector)) |>
  select(Symbol, Name, Sector, earn_yield, div_yield,
         log_mktcap, log_ps, log_pb, range52)

# negative price/book gives NaN when we take the log,
# so check for missing values and drop those rows

colSums(is.na(stocks))

stocks <- stocks |>
  drop_na()

nrow(stocks)
glimpse(stocks)


# 2. Bring in all_stocks_5yr.csv (about 619,000 rows)

prices <- read.csv(file=file.choose())
head(prices,10)
glimpse(prices)

# make date an actual date, and rename Name to Symbol
# so it matches the financials data set

prices <- prices |>
  mutate(date = as.Date(date)) |>
  rename(Symbol = Name)

range(prices$date)
n_distinct(prices$Symbol)

# daily return = (today's close / yesterday's close) - 1,
# calculated separately for each stock

prices <- prices |>
  arrange(Symbol, date) |>
  group_by(Symbol) |>
  mutate(ret = close / lag(close) - 1) |>
  ungroup() |>
  filter(!is.na(ret))

# Data quirk #4: look for very large one-day moves

prices |>
  filter(ret < -0.40 | ret > 0.60) |>
  select(Symbol, date, close, ret)

# These are not real losses:
#   - spin-offs (EBAY -> PayPal, BAX -> Baxalta,
#     NI -> Columbia Pipealine, DISCA/DISCK share dividend)
#     drop the price but shareholders got new shares
#   - LNT has one bad price on one day (down then right back up)
# VRTX +62% was a real jump (drug trial news), so we keep it.
# We set the fake moves to a 0% return

prices <- prices |>
  mutate(ret = ifelse(ret < -0.40 | (Symbol == "LNT" & ret > 0.60),
                      0, ret))

# keep only companies that are in our cleaned
# financials data, and attach each one's sector
# and dividend yield

prices <- prices |>
  inner_join(stocks |> select(Symbol, Sector, div_yield),
             by = "Symbol")

n_distinct(prices$Symbol)

# The prices don't include dividends. We approximate the
# total return by adding each company's dividend yield,
# spread evenly over the ~252 trading days in a year

prices <- prices |>
  mutate(tot_ret = ret + div_yield / 100 / 252)

# the "market" each day = the average return of all
# stocks that day (an equal-weight S&P 500)

market <- prices |>
  group_by(date) |>
  summarize(mkt_ret = mean(tot_ret))

head(market)

# 3. Volatility and beta for each stock

# volatility = standard deviation of daily returns,
#              annualized by multiplying by sqrt(252)
# beta       = cov(stock, market) / var(market)
#              beta > 1 moves more than the market,
#              beta < 1 moves less
# we only keep stocks with at least 3 years
# (750 trading days) of history

risk <- prices |>
  inner_join(market, by = "date") |>
  group_by(Symbol) |>
  summarize(days = n(),
            vol  = sd(ret) * sqrt(252) * 100,
            beta = cov(ret, mkt_ret) / var(mkt_ret)) |>
  filter(days >= 750)

summary(risk)

# add volatility and beta to the stocks data set

stocks_full <- stocks |>
  inner_join(risk |> select(Symbol, vol, beta), by = "Symbol")

nrow(stocks_full)
glimpse(stocks_full)

# 4. Daily returns for each sector (for the Sharpe ratios later)
# each sector's daily return = average of its stocks
# that day (an equal-weight sector portfolio)

sector_ret <- prices |>
  group_by(Sector, date) |>
  summarize(sec_ret = mean(tot_ret), .groups = "drop")

# put it in "wide" form: one column per sector,
# plus a column for the whole market

sector_wide <- sector_ret |>
  pivot_wider(names_from = Sector, values_from = sec_ret) |>
  inner_join(market, by = "date") |>
  arrange(date)

head(sector_wide)
nrow(sector_wide)

# 5. Exploring the data
# final breakdown of sectors

breakdown3 <- stocks_full |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown3

# baseline accuracy: if we always guessed the biggest
# sector, how often would we be right? Any classifier
# we build later has to beat this

max(breakdown3$pct)

# median of each predictor by sector

stocks_full |>
  group_by(Sector) |>
  summarize(across(earn_yield:beta, median)) |>
  print(width = Inf)

# correlations between the predictors

stocks_full |>
  select(earn_yield:beta) |>
  cor() |>
  round(2)

# boxplots of every predictor by sector.
# pivot_longer stacks the 8 predictors into one
# column so ggplot can make one panel per variable

stocks_full |>
  pivot_longer(earn_yield:beta, names_to = "variable",
               values_to = "value") |>
  ggplot(aes(x = value, y = Sector)) +
  geom_boxplot(fill = "purple3", alpha = 0.6) +
  facet_wrap(~variable, scales = "free_x", ncol = 4) +
  labs(x = NULL, y = NULL) +
  ggtitle("Financial Profile by Sector")

# risk vs. return for each sector

sector_ret |>
  group_by(Sector) |>
  summarize(ann_ret = mean(sec_ret) * 252 * 100,
            ann_vol = sd(sec_ret) * sqrt(252) * 100) |>
  ggplot(aes(x = ann_vol, y = ann_ret)) +
  geom_point(color = "purple3", size = 3) +
  geom_text(aes(label = Sector), vjust = -0.8, size = 3) +
  labs(x = "Annualized volatility (%)",
       y = "Annualized return incl. dividends (%)") +
  ggtitle("Risk vs. Return by Sector, 2013-2018")

# The data sets we carry into the modeling:
#   stocks_full : one row per company, Sector + 8 predictors
#   sector_wide : daily returns for each sector + market
