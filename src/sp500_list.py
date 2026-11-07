"""Standard S&P 500, S&P 100, and Expanded Tech Stock Universes."""

# Top 101 companies in the S&P 100 (OEX)
SP100_TICKERS = [
    "AAPL", "ABNB", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMZN", "AVGO",
    "AXP", "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "BRK-B", "C", "CAT",
    "CHTR", "CL", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS", "CVX",
    "DHR", "DIS", "DOW", "DUK", "EMR", "EXC", "F", "FDX", "GD", "GE",
    "GILD", "GM", "GOOG", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU",
    "JNJ", "JPM", "KHC", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD",
    "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE", "NFLX",
    "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "PM", "PYPL", "QCOM", "RTX",
    "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS", "TSLA", "TXN",
    "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM"
]

# Comprehensive Technology Universe segmented across Sub-Industries:
TECH_EXPANDED_TICKERS = [
    # Semiconductors
    "NVDA", "AMD", "AVGO", "QCOM", "INTC", "TXN", "MU", "AMAT", "LRCX", "KLAC", "ADI", "MRVL",
    # Software (Infrastructure & Applications)
    "MSFT", "ORCL", "ADBE", "CRM", "NOW", "INTU", "PANW", "CRWD", "SNOW", "PLTR", "DDOG", "NET",
    # Tech Hardware, Systems & Networking
    "AAPL", "CSCO", "IBM", "ANET", "DELL", "HPQ", "WDC", "STX",
    # Internet Content & Information Platforms
    "GOOGL", "GOOG", "META", "NFLX", "AMZN"
]

# Full S&P 500 Index Universe (500+ constituents across all 11 GICS sectors)
SP500_TICKERS = [
    "A", "AAL", "AAPL", "ABBV", "ABNB", "ABT", "ACGL", "ACN", "ADBE", "ADI",
    "ADM", "ADP", "ADSK", "AEE", "AEP", "AES", "AFL", "AIG", "AIZ", "AJG",
    "AKAM", "ALB", "ALGN", "ALL", "ALLE", "AMAT", "AMCR", "AMD", "AME", "AMGN",
    "AMP", "AMT", "AMZN", "ANET", "ANSS", "AON", "AOS", "APA", "APD", "APH",
    "APTV", "ARE", "ATO", "AVB", "AVGO", "AVY", "AWK", "AXON", "AXP", "AZO",
    "BA", "BAC", "BALL", "BAX", "BBWI", "BBY", "BDX", "BEN", "BF-B", "BG",
    "BIIB", "BIO", "BK", "BKNG", "BKR", "BLDR", "BLK", "BMY", "BR", "BRK-B",
    "BRO", "BSX", "BWA", "BX", "BXP", "C", "CAG", "CAH", "CARR", "CAT",
    "CB", "CBOE", "CBRE", "CCI", "CCL", "CDNS", "CDW", "CE", "CEG", "CF",
    "CFG", "CHD", "CHRW", "CHTR", "CI", "CINF", "CL", "CLX", "CMA", "CMCSA",
    "CME", "CMG", "CMI", "CMS", "CNC", "CNP", "COF", "COO", "COP", "COR",
    "COST", "CPAY", "CPB", "CPRT", "CPT", "CRL", "CRM", "CRWD", "CSCO", "CSGP",
    "CSX", "CTAS", "CTLT", "CTRA", "CTSH", "CTVA", "CVS", "CVX", "CZR", "D",
    "DAL", "DAY", "DD", "DE", "DECK", "DELL", "DFS", "DG", "DGX", "DHI",
    "DHR", "DIS", "DLR", "DLTR", "DOC", "DOV", "DOW", "DPZ", "DRI", "DTE",
    "DUK", "DVA", "DVN", "DXCM", "EA", "EBAY", "ECL", "ED", "EFX", "EG",
    "EIX", "EL", "ELV", "EMN", "EMR", "ENPH", "EOG", "EPAM", "EQIX", "EQR",
    "EQT", "ERIE", "ES", "ESS", "ETN", "ETR", "ETSY", "EVRG", "EW", "EXC",
    "EXPD", "EXPE", "EXR", "F", "FANG", "FAST", "FCX", "FDS", "FDX", "FE",
    "FFIV", "FI", "FICO", "FIS", "FITB", "FLT", "FMC", "FOX", "FOXA", "FRT",
    "FSLR", "FTNT", "FTV", "GD", "GE", "GEHC", "GEV", "GEN", "GILD", "GIS",
    "GL", "GLW", "GM", "GNRC", "GOOG", "GOOGL", "GPC", "GPN", "GRMN", "GS",
    "GWW", "HAL", "HAS", "HBAN", "HCA", "HD", "HES", "HIG", "HII", "HLT",
    "HOLX", "HON", "HPE", "HPQ", "HRL", "HSIC", "HST", "HSY", "HUBB", "HUM",
    "HWM", "IBM", "ICE", "IDXX", "IEX", "IFF", "INCY", "INTC", "INTU", "INVH",
    "IP", "IPG", "IQV", "IR", "IRM", "ISRG", "IT", "ITW", "IVZ", "J",
    "JBHT", "JBL", "JCI", "JKHY", "JNJ", "JNPR", "JPM", "K", "KDP", "KEY",
    "KEYS", "KHC", "KIM", "KLAC", "KMB", "KMI", "KMX", "KO", "KR", "KVUE",
    "L", "LDOS", "LEN", "LH", "LHX", "LIN", "LKQ", "LLY", "LMT", "LNT",
    "LOW", "LRCX", "LULU", "LUV", "LVS", "LW", "LYB", "LYV", "MA", "MAA",
    "MAR", "MAS", "MCD", "MCHP", "MCK", "MCO", "MDLZ", "MDT", "MET", "META",
    "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC", "MMM", "MNST", "MO", "MOH",
    "MOS", "MPC", "MPWR", "MRK", "MRNA", "MS", "MSCI", "MSFT", "MSI", "MTB",
    "MTCH", "MTD", "MU", "NCLH", "NDAQ", "NDSN", "NEE", "NEM", "NFLX", "NI",
    "NKE", "NOC", "NOW", "NRG", "NSC", "NTAP", "NTRS", "NUE", "NVDA", "NVR",
    "NWL", "NWS", "NWSA", "NXPI", "O", "ODFL", "OKE", "OMC", "ON", "ORCL",
    "ORLY", "OTIS", "OXY", "PANW", "PARA", "PAYC", "PAYX", "PCAR", "PCG", "PEG",
    "PEP", "PFE", "PFG", "PG", "PGR", "PH", "PHM", "PKG", "PLD", "PLTR",
    "PM", "PNC", "PNR", "PNW", "PODD", "POOL", "PPG", "PPL", "PRU", "PSA",
    "PSX", "PTC", "PWR", "PXD", "PYPL", "QCOM", "QRVO", "RCL", "REG", "REGN",
    "RF", "RHI", "RJF", "RL", "RMD", "ROK", "ROL", "ROP", "ROST", "RSG",
    "RTX", "RVTY", "SBAC", "SBUX", "SCHW", "SHW", "SJM", "SLB", "SMCI", "SNA",
    "SNPS", "SO", "SOLV", "SPG", "SPGI", "SRE", "STE", "STLD", "STT", "STX",
    "STZ", "SWK", "SWKS", "SYF", "SYK", "SYY", "T", "TAP", "TDG", "TDY",
    "TECH", "TEL", "TER", "TFC", "TFX", "TGT", "TJX", "TMO", "TMUS", "TPR",
    "TRGP", "TRMB", "TROW", "TRV", "TSCO", "TSLA", "TSN", "TT", "TTWO", "TXN",
    "TXT", "TYL", "UAL", "UBER", "UDR", "UHS", "ULTA", "UNH", "UNP", "UPS",
    "URI", "USB", "V", "VFC", "VICI", "VLO", "VLTO", "VMC", "VNO", "VRSK",
    "VRSN", "VRTX", "VST", "VTR", "VTRS", "VZ", "WAB", "WAT", "WBA", "WBD",
    "WDC", "WEC", "WELL", "WFC", "WM", "WMB", "WMT", "WRB", "WST", "WTW",
    "WY", "WYNN", "XEL", "XOM", "XYL", "YUM", "ZBH", "ZBRA", "ZTS"
]

# Hang Seng Index (HSI) Mainland China Constituents (50 H-Shares, Red Chips & Mainland Tech Giants)
HSI_MAINLAND_TICKERS = [
    # 1. Mainland China Tech, Internet, E-Commerce & Semiconductors (15)
    "0700.HK",  # Tencent Holdings (腾讯控股)
    "9988.HK",  # Alibaba Group (阿里巴巴-W)
    "3690.HK",  # Meituan (美团-W)
    "1810.HK",  # Xiaomi Corp (小米集团-W)
    "9618.HK",  # JD.com (京东集团-SW)
    "9999.HK",  # NetEase (网易-S)
    "9888.HK",  # Baidu (百度集团-SW)
    "1024.HK",  # Kuaishou Technology (快手-W)
    "9961.HK",  # Trip.com Group (携程集团-S)
    "0981.HK",  # SMIC (中芯国际)
    "0992.HK",  # Lenovo Group (联想集团)
    "2382.HK",  # Sunny Optical (舜宇光学科技)
    "0285.HK",  # BYD Electronic (比亚迪电子)
    "6618.HK",  # JD Health (京东健康)
    "0241.HK",  # Alibaba Health (阿里健康)
    # 2. Mainland China Banking & Insurance Heavyweights - H-Shares (8)
    "0939.HK",  # China Construction Bank / CCB (建设银行)
    "1398.HK",  # ICBC (工商银行)
    "3988.HK",  # Bank of China (中国银行)
    "1288.HK",  # Agricultural Bank of China (农业银行)
    "3968.HK",  # China Merchants Bank (招商银行)
    "3328.HK",  # Bank of Communications (交通银行)
    "2318.HK",  # Ping An Insurance (中国平安)
    "2628.HK",  # China Life Insurance (中国人寿)
    # 3. Mainland China EV, Autos & Advanced Manufacturing (6)
    "1211.HK",  # BYD Company (比亚迪股份)
    "2015.HK",  # Li Auto (理想汽车-W)
    "0175.HK",  # Geely Automobile (吉利汽车)
    "6690.HK",  # Haier Smart Home (海尔智家)
    "2313.HK",  # Shenzhou International (申洲国际)
    "0968.HK",  # Xinyi Solar (信义光能)
    # 4. Mainland China Telecom, Energy, Mining & Utilities SOEs (10)
    "0941.HK",  # China Mobile (中国移动)
    "0762.HK",  # China Unicom (中国联通)
    "0883.HK",  # CNOOC (中国海洋石油)
    "0857.HK",  # PetroChina (中国石油股份)
    "0386.HK",  # Sinopec Corp (中国石油化工股份)
    "1088.HK",  # China Shenhua Energy (中国神华)
    "2899.HK",  # Zijin Mining Group (紫金矿业)
    "1378.HK",  # China Hongqiao Group (中国宏桥)
    "0836.HK",  # China Resources Power (华润电力)
    "2688.HK",  # ENN Energy (新奥能源)
    # 5. Mainland China Consumer, Healthcare, SOE Property & Conglomerates (11)
    "9633.HK",  # Nongfu Spring (农夫山泉)
    "2020.HK",  # ANTA Sports (安踏体育)
    "2319.HK",  # China Mengniu Dairy (蒙牛乳业)
    "0291.HK",  # China Resources Beer (华润啤酒)
    "9901.HK",  # New Oriental Education (新东方-S)
    "1093.HK",  # CSPC Pharmaceutical (石药集团)
    "1177.HK",  # Sino Biopharmaceutical (中国生物制药)
    "2269.HK",  # WuXi Biologics (药明生物)
    "1109.HK",  # China Resources Land (华润置地)
    "0688.HK",  # China Overseas Land & Investment (中国海外发展)
    "0267.HK",  # CITIC Limited (中信股份)
]

# Top 56 Hang Seng Index (HSI) Constituents (50 Mainland China Leaders + 6 Core HK HSI Heavyweights)
HK_TOP_TICKERS = HSI_MAINLAND_TICKERS + [
    # 6. Core Hong Kong / International HSI Index Heavyweights (6)
    "0005.HK",  # HSBC Holdings (汇丰控股)
    "1299.HK",  # AIA Group (友邦保险)
    "0388.HK",  # Hong Kong Exchanges & Clearing / HKEX (香港交易所)
    "0011.HK",  # Hang Seng Bank (恒生银行)
    "0002.HK",  # CLP Holdings (中电控股)
    "0016.HK",  # Sun Hung Kai Properties (新鸿基地产)
]

# Classic Prime Era Universe (2000-2016 Out-of-Sample Reliability Validation - 36 Iconic Stocks)
CLASSIC_PRIME_2000_2016_TICKERS = [
    # 1. Early-2000s Tech & Mobile Titans (Boom & Bust Stress Test)
    "BB",     # BlackBerry (RIM) - 2003-2008 smartphone prime, then secular decline
    "NOK",    # Nokia - Pre-iPhone mobile leader (2000 & 2005-2007 peaks)
    "INTC",   # Intel - PC/Server CPU dominance
    "CSCO",   # Cisco Systems - Internet networking leader
    "IBM",    # IBM - Enterprise services/buyback prime (peaked 2013)
    "HPQ",    # HP - 2000s PC & printing leader
    "ORCL",   # Oracle - Enterprise database titan
    "EBAY",   # eBay - Early e-commerce & PayPal era prime
    # 2. 2003-2016 Consumer Tech & Internet Disruptors (Prime Growth Phase)
    "AAPL",   # Apple - iPod (2003), iPhone (2007), iPad (2010) prime
    "AMZN",   # Amazon - Post-Dot-Com e-commerce & early AWS expansion
    "GOOGL",  # Google (2004 IPO) - Search & Android prime
    "NFLX",   # Netflix (2002 IPO) - DVD-to-streaming prime
    "BKNG",   # Booking Holdings (Priceline) - 2003-2015 travel compounder
    "BIDU",   # Baidu (2005 IPO) - China internet prime (2005-2014)
    # 3. 2002-2013 Commodity, Oil & China-Supercycle Giants
    "XOM",    # ExxonMobil - #1 world market cap leader (2005-2013)
    "SLB",    # Schlumberger - Oilfield services supercycle prime
    "HAL",    # Halliburton - 2003-2014 energy boom
    "FCX",    # Freeport-McMoRan - Copper & gold supercycle monster
    "VALE",   # Vale - Iron ore / emerging-market boom (2002-2011)
    "NEM",    # Newmont - 2001-2011 secular gold bull run
    # 4. Industrial & Global Trade Bellwethers
    "GE",     # General Electric - #1 conglomerate bellwether of the 2000s
    "CAT",    # Caterpillar - Global mining & infrastructure supercycle
    "DE",     # Deere & Co. - 2003-2013 agriculture boom
    "BA",     # Boeing - Aerospace cycles (2003-2007 & 2012-2016)
    "FDX",    # FedEx - Global trade & logistics barometer
    # 5. Pre-2008 Financial Titans (2003-2007 Boom + 2008 GFC Crash Test)
    "C",      # Citigroup - Pre-2008 banking giant
    "AIG",    # AIG - Pre-2008 insurance giant
    "BAC",    # Bank of America - 2000-2007 boom, GFC, 2012-2016 recovery
    "GS",     # Goldman Sachs - Investment banking leader
    "JPM",    # JPMorgan Chase - Fortress bank across cycles
    # 6. 2000-2016 Retail, Consumer & Biotech Icons
    "GILD",   # Gilead Sciences - 2000-2015 HIV/HCV biotech prime (peaked 2015)
    "BIIB",   # Biogen - 2009-2015 biotech bull market prime (peaked 2015)
    "SBUX",   # Starbucks - Global store expansion prime
    "NKE",    # Nike - Global athletic brand prime
    "BBY",    # Best Buy - 2000-2007 electronics retail prime
    "M",      # Macy's - Department store prime (peaked 2015)
]



