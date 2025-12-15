import React, { useState, useMemo } from 'react';
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Area, AreaChart } from 'recharts';
import { TrendingUp, TrendingDown, AlertTriangle, CheckCircle } from 'lucide-react';

const MicrosoftDashboard = () => {
  const [selectedMetric, setSelectedMetric] = useState('profitability');
  const [forecastYears, setForecastYears] = useState(2);

  // Parse CSV data
  const rawData = `filing_date,report_period,revenues,cost_of_revenue,gross_profit,operating_income,net_income,eps,total_debt,total_equity,total_assets,total_liabilities,current_assets,current_liabilities,cash_and_cash_equivalents,accounts_receivable_net,quick_assets,cash_from_operations,capital_expenditures
2018-08-03,2018-06-30,110360000000.0,0.0,72007000000.0,35058000000.0,16571000000.0,2.13,72242000000.0,82718000000.0,258848000000.0,176130000000.0,169662000000.0,58488000000.0,11946000000.0,26481000000.0,38427000000.0,43884000000.0,11632000000.0
2019-08-01,2019-06-30,125843000000.0,0.0,82933000000.0,42959000000.0,39240000000.0,5.06,66662000000.0,102330000000.0,286556000000.0,184226000000.0,175552000000.0,69420000000.0,11356000000.0,29524000000.0,40880000000.0,52185000000.0,13925000000.0
2020-07-30,2020-06-30,143015000000.0,0.0,96937000000.0,52959000000.0,44281000000.0,5.76,59578000000.0,118304000000.0,301311000000.0,183007000000.0,181915000000.0,72310000000.0,13576000000.0,32011000000.0,45587000000.0,60675000000.0,15441000000.0
2021-07-29,2021-06-30,168088000000.0,0.0,115856000000.0,69916000000.0,61271000000.0,8.05,50074000000.0,141988000000.0,333779000000.0,191791000000.0,184406000000.0,88657000000.0,14224000000.0,38043000000.0,52267000000.0,76740000000.0,20622000000.0
2022-07-28,2022-06-30,198270000000.0,0.0,135620000000.0,83383000000.0,72738000000.0,9.65,47032000000.0,166542000000.0,364840000000.0,198298000000.0,169684000000.0,95082000000.0,13931000000.0,44261000000.0,58192000000.0,89035000000.0,23886000000.0
2023-07-27,2023-06-30,211915000000.0,0.0,146052000000.0,88523000000.0,72361000000.0,9.68,41990000000.0,206223000000.0,411976000000.0,205753000000.0,184257000000.0,104149000000.0,34704000000.0,48688000000.0,83392000000.0,87582000000.0,28107000000.0
2024-07-30,2024-06-30,245122000000.0,0.0,171008000000.0,109433000000.0,88136000000.0,11.8,42688000000.0,268477000000.0,512163000000.0,243686000000.0,159734000000.0,125286000000.0,18315000000.0,56924000000.0,75239000000.0,118548000000.0,44477000000.0
2025-07-30,2025-06-30,281724000000.0,0.0,193893000000.0,128528000000.0,101832000000.0,13.64,40152000000.0,343479000000.0,619003000000.0,275524000000.0,191131000000.0,141218000000.0,30242000000.0,69905000000.0,100147000000.0,136162000000.0,64551000000.0`;

  const data = useMemo(() => {
    const lines = rawData.trim().split('\n').slice(1);
    return lines.map(line => {
      const values = line.split(',');
      const rev = parseFloat(values[2]) || 0;
      const grossProfit = parseFloat(values[4]) || 0;
      const opIncome = parseFloat(values[5]) || 0;
      const netIncome = parseFloat(values[6]) || 0;
      const totalDebt = parseFloat(values[8]) || 0;
      const totalEquity = parseFloat(values[9]) || 0;
      const totalAssets = parseFloat(values[10]) || 0;
      const currentAssets = parseFloat(values[12]) || 0;
      const currentLiabilities = parseFloat(values[13]) || 0;
      const cash = parseFloat(values[14]) || 0;
      const quickAssets = parseFloat(values[16]) || 0;
      const cashFromOps = parseFloat(values[17]) || 0;
      const capEx = parseFloat(values[18]) || 0;

      return {
        year: values[1].split('-')[0],
        revenue: rev / 1e9,
        grossMargin: rev > 0 ? (grossProfit / rev * 100) : 0,
        opMargin: rev > 0 ? (opIncome / rev * 100) : 0,
        netMargin: rev > 0 ? (netIncome / rev * 100) : 0,
        roe: totalEquity > 0 ? (netIncome / totalEquity * 100) : 0,
        roa: totalAssets > 0 ? (netIncome / totalAssets * 100) : 0,
        currentRatio: currentLiabilities > 0 ? (currentAssets / currentLiabilities) : 0,
        quickRatio: currentLiabilities > 0 ? (quickAssets / currentLiabilities) : 0,
        cashRatio: currentLiabilities > 0 ? (cash / currentLiabilities) : 0,
        debtToEquity: totalEquity > 0 ? (totalDebt / totalEquity) : 0,
        debtToAssets: totalAssets > 0 ? (totalDebt / totalAssets * 100) : 0,
        equityRatio: totalAssets > 0 ? (totalEquity / totalAssets * 100) : 0,
        freeCashFlow: (cashFromOps - capEx) / 1e9,
        capExToRev: rev > 0 ? (capEx / rev * 100) : 0,
        revenueGrowth: 0
      };
    }).filter(d => d.year >= '2018');
  }, []);

  // Calculate revenue growth
  const enrichedData = useMemo(() => {
    return data.map((d, i) => {
      if (i > 0) {
        const prevRev = data[i - 1].revenue;
        d.revenueGrowth = prevRev > 0 ? ((d.revenue - prevRev) / prevRev * 100) : 0;
      }
      return d;
    });
  }, [data]);

  // Forecasting
  const forecastData = useMemo(() => {
    if (enrichedData.length < 3) return [];
    
    const lastYear = parseInt(enrichedData[enrichedData.length - 1].year);
    const recentData = enrichedData.slice(-3);
    
    // Calculate CAGR for revenue
    const avgGrowth = recentData.reduce((sum, d) => sum + d.revenueGrowth, 0) / recentData.length;
    const lastRevenue = enrichedData[enrichedData.length - 1].revenue;
    const lastNetMargin = enrichedData[enrichedData.length - 1].netMargin;
    
    const forecasts = [];
    for (let i = 1; i <= forecastYears; i++) {
      const projectedRev = lastRevenue * Math.pow(1 + avgGrowth / 100, i);
      forecasts.push({
        year: (lastYear + i).toString(),
        revenue: projectedRev,
        netMargin: lastNetMargin,
        projected: true
      });
    }
    
    return [...enrichedData, ...forecasts];
  }, [enrichedData, forecastYears]);

  // Risk Assessment
  const riskAssessment = useMemo(() => {
    if (enrichedData.length === 0) return { score: 0, risks: [], strengths: [] };
    
    const latest = enrichedData[enrichedData.length - 1];
    const risks = [];
    const strengths = [];
    let score = 100;

    // Liquidity risks
    if (latest.currentRatio < 1.0) {
      risks.push({ type: 'Liquidity', msg: 'Current ratio below 1.0 - potential liquidity concerns', severity: 'high' });
      score -= 15;
    } else if (latest.currentRatio > 1.5) {
      strengths.push('Strong current ratio indicating good short-term liquidity');
    }

    // Leverage risks
    if (latest.debtToEquity > 1.0) {
      risks.push({ type: 'Leverage', msg: 'Debt-to-Equity above 1.0 - moderate leverage', severity: 'medium' });
      score -= 10;
    } else {
      strengths.push('Conservative debt levels relative to equity');
    }

    // Profitability
    if (latest.netMargin < 10) {
      risks.push({ type: 'Profitability', msg: 'Net margin below 10% - profitability concerns', severity: 'medium' });
      score -= 10;
    } else if (latest.netMargin > 25) {
      strengths.push('Exceptional net profit margin above 25%');
    }

    // Growth
    if (latest.revenueGrowth < 0) {
      risks.push({ type: 'Growth', msg: 'Negative revenue growth - declining sales', severity: 'high' });
      score -= 20;
    } else if (latest.revenueGrowth > 10) {
      strengths.push('Strong double-digit revenue growth');
    }

    // ROE
    if (latest.roe > 20) {
      strengths.push('Excellent return on equity above 20%');
    }

    // Free Cash Flow
    if (latest.freeCashFlow < 0) {
      risks.push({ type: 'Cash Flow', msg: 'Negative free cash flow - burning cash', severity: 'high' });
      score -= 15;
    }

    return { score: Math.max(0, score), risks, strengths };
  }, [enrichedData]);

  const renderMetricChart = () => {
    switch(selectedMetric) {
      case 'profitability':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart data={enrichedData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="year" />
              <YAxis label={{ value: 'Margin (%)', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value) => `${value.toFixed(2)}%`} />
              <Legend />
              <Line type="monotone" dataKey="grossMargin" stroke="#10b981" name="Gross Margin" strokeWidth={2} />
              <Line type="monotone" dataKey="opMargin" stroke="#3b82f6" name="Operating Margin" strokeWidth={2} />
              <Line type="monotone" dataKey="netMargin" stroke="#8b5cf6" name="Net Margin" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        );
      
      case 'liquidity':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart data={enrichedData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="year" />
              <YAxis label={{ value: 'Ratio', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value) => value.toFixed(2)} />
              <Legend />
              <Line type="monotone" dataKey="currentRatio" stroke="#10b981" name="Current Ratio" strokeWidth={2} />
              <Line type="monotone" dataKey="quickRatio" stroke="#3b82f6" name="Quick Ratio" strokeWidth={2} />
              <Line type="monotone" dataKey="cashRatio" stroke="#f59e0b" name="Cash Ratio" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        );
      
      case 'leverage':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <LineChart data={enrichedData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="year" />
              <YAxis label={{ value: 'Ratio / %', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value) => value.toFixed(2)} />
              <Legend />
              <Line type="monotone" dataKey="debtToEquity" stroke="#ef4444" name="Debt-to-Equity" strokeWidth={2} />
              <Line type="monotone" dataKey="debtToAssets" stroke="#f59e0b" name="Debt-to-Assets %" strokeWidth={2} />
              <Line type="monotone" dataKey="equityRatio" stroke="#10b981" name="Equity Ratio %" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        );
      
      case 'returns':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <BarChart data={enrichedData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="year" />
              <YAxis label={{ value: 'Return (%)', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value) => `${value.toFixed(2)}%`} />
              <Legend />
              <Bar dataKey="roe" fill="#8b5cf6" name="ROE" />
              <Bar dataKey="roa" fill="#3b82f6" name="ROA" />
            </BarChart>
          </ResponsiveContainer>
        );
      
      case 'forecast':
        return (
          <ResponsiveContainer width="100%" height={350}>
            <AreaChart data={forecastData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="year" />
              <YAxis label={{ value: 'Revenue ($B)', angle: -90, position: 'insideLeft' }} />
              <Tooltip formatter={(value) => `$${value.toFixed(1)}B`} />
              <Legend />
              <Area type="monotone" dataKey="revenue" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.6} name="Revenue" />
            </AreaChart>
          </ResponsiveContainer>
        );
      
      default:
        return null;
    }
  };

  const latest = enrichedData[enrichedData.length - 1] || {};

  return (
    <div className="w-full h-full bg-gradient-to-br from-slate-50 to-slate-100 p-6 overflow-auto">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="bg-white rounded-lg shadow-lg p-6 border-l-4 border-blue-600">
          <h1 className="text-3xl font-bold text-gray-800 mb-2">Microsoft Financial Analysis Dashboard</h1>
          <p className="text-gray-600">Comprehensive ratio analysis, risk assessment, and forecasting (FY 2018 - 2025)</p>
        </div>

        {/* Key Metrics Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white rounded-lg shadow p-4 border-t-4 border-blue-500">
            <div className="text-sm text-gray-600 mb-1">Revenue (2025)</div>
            <div className="text-2xl font-bold text-gray-800">${latest.revenue?.toFixed(1)}B</div>
            <div className="flex items-center text-sm mt-2">
              <TrendingUp className="w-4 h-4 text-green-500 mr-1" />
              <span className="text-green-600">+{latest.revenueGrowth?.toFixed(1)}% YoY</span>
            </div>
          </div>

          <div className="bg-white rounded-lg shadow p-4 border-t-4 border-purple-500">
            <div className="text-sm text-gray-600 mb-1">Net Margin</div>
            <div className="text-2xl font-bold text-gray-800">{latest.netMargin?.toFixed(1)}%</div>
            <div className="text-sm text-gray-600 mt-2">Industry-leading profitability</div>
          </div>

          <div className="bg-white rounded-lg shadow p-4 border-t-4 border-green-500">
            <div className="text-sm text-gray-600 mb-1">Return on Equity</div>
            <div className="text-2xl font-bold text-gray-800">{latest.roe?.toFixed(1)}%</div>
            <div className="text-sm text-gray-600 mt-2">Strong shareholder returns</div>
          </div>

          <div className="bg-white rounded-lg shadow p-4 border-t-4 border-amber-500">
            <div className="text-sm text-gray-600 mb-1">Current Ratio</div>
            <div className="text-2xl font-bold text-gray-800">{latest.currentRatio?.toFixed(2)}</div>
            <div className="text-sm text-gray-600 mt-2">Solid liquidity position</div>
          </div>
        </div>

        {/* Risk Assessment */}
        <div className="bg-white rounded-lg shadow-lg p-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-xl font-bold text-gray-800">Risk Assessment</h2>
            <div className="flex items-center">
              <span className="text-sm text-gray-600 mr-2">Financial Health Score:</span>
              <span className={`text-2xl font-bold ${riskAssessment.score >= 80 ? 'text-green-600' : riskAssessment.score >= 60 ? 'text-amber-600' : 'text-red-600'}`}>
                {riskAssessment.score}/100
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Risks */}
            <div>
              <h3 className="font-semibold text-gray-700 mb-3 flex items-center">
                <AlertTriangle className="w-5 h-5 text-amber-500 mr-2" />
                Risk Factors
              </h3>
              {riskAssessment.risks.length === 0 ? (
                <p className="text-sm text-green-600">No significant risk factors identified</p>
              ) : (
                <div className="space-y-2">
                  {riskAssessment.risks.map((risk, idx) => (
                    <div key={idx} className={`p-3 rounded border-l-4 ${risk.severity === 'high' ? 'bg-red-50 border-red-500' : 'bg-amber-50 border-amber-500'}`}>
                      <div className="font-medium text-sm text-gray-800">{risk.type}</div>
                      <div className="text-sm text-gray-600">{risk.msg}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Strengths */}
            <div>
              <h3 className="font-semibold text-gray-700 mb-3 flex items-center">
                <CheckCircle className="w-5 h-5 text-green-500 mr-2" />
                Key Strengths
              </h3>
              {riskAssessment.strengths.length === 0 ? (
                <p className="text-sm text-gray-600">Analyzing strengths...</p>
              ) : (
                <div className="space-y-2">
                  {riskAssessment.strengths.map((strength, idx) => (
                    <div key={idx} className="p-3 rounded bg-green-50 border-l-4 border-green-500">
                      <div className="text-sm text-gray-700">{strength}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Chart Section */}
        <div className="bg-white rounded-lg shadow-lg p-6">
          <div className="flex flex-wrap items-center justify-between mb-6 gap-4">
            <h2 className="text-xl font-bold text-gray-800">Financial Metrics Analysis</h2>
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => setSelectedMetric('profitability')}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition ${selectedMetric === 'profitability' ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
              >
                Profitability
              </button>
              <button
                onClick={() => setSelectedMetric('liquidity')}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition ${selectedMetric === 'liquidity' ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
              >
                Liquidity
              </button>
              <button
                onClick={() => setSelectedMetric('leverage')}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition ${selectedMetric === 'leverage' ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
              >
                Leverage
              </button>
              <button
                onClick={() => setSelectedMetric('returns')}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition ${selectedMetric === 'returns' ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
              >
                Returns
              </button>
              <button
                onClick={() => setSelectedMetric('forecast')}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition ${selectedMetric === 'forecast' ? 'bg-blue-600 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'}`}
              >
                Forecast
              </button>
            </div>
          </div>

          {selectedMetric === 'forecast' && (
            <div className="mb-4 flex items-center gap-3">
              <label className="text-sm font-medium text-gray-700">Forecast Years:</label>
              <select
                value={forecastYears}
                onChange={(e) => setForecastYears(parseInt(e.target.value))}
                className="px-3 py-1 border border-gray-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value={1}>1 Year</option>
                <option value={2}>2 Years</option>
                <option value={3}>3 Years</option>
                <option value={5}>5 Years</option>
              </select>
            </div>
          )}

          {renderMetricChart()}
        </div>

        {/* Detailed Ratios Table */}
        <div className="bg-white rounded-lg shadow-lg p-6">
          <h2 className="text-xl font-bold text-gray-800 mb-4">Latest Financial Ratios (FY 2025)</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div>
              <h3 className="font-semibold text-gray-700 mb-3 text-sm uppercase tracking-wide">Profitability</h3>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Gross Margin</span>
                  <span className="font-medium">{latest.grossMargin?.toFixed(2)}%</span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Operating Margin</span>
                  <span className="font-medium">{latest.opMargin?.toFixed(2)}%</span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Net Margin</span>
                  <span className="font-medium">{latest.netMargin?.toFixed(2)}%</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-gray-600">ROE</span>
                  <span className="font-medium">{latest.roe?.toFixed(2)}%</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-gray-600">ROA</span>
                  <span className="font-medium">{latest.roa?.toFixed(2)}%</span>
                </div>
              </div>
            </div>

            <div>
              <h3 className="font-semibold text-gray-700 mb-3 text-sm uppercase tracking-wide">Liquidity</h3>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Current Ratio</span>
                  <span className="font-medium">{latest.currentRatio?.toFixed(2)}</span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Quick Ratio</span>
                  <span className="font-medium">{latest.quickRatio?.toFixed(2)}</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-gray-600">Cash Ratio</span>
                  <span className="font-medium">{latest.cashRatio?.toFixed(2)}</span>
                </div>
              </div>
            </div>

            <div>
              <h3 className="font-semibold text-gray-700 mb-3 text-sm uppercase tracking-wide">Leverage & Efficiency</h3>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Debt-to-Equity</span>
                  <span className="font-medium">{latest.debtToEquity?.toFixed(2)}</span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Debt-to-Assets</span>
                  <span className="font-medium">{latest.debtToAssets?.toFixed(2)}%</span>
                </div>
                <div className="flex justify-between py-2 border-b">
                  <span className="text-gray-600">Free Cash Flow</span>
                  <span className="font-medium">${latest.freeCashFlow?.toFixed(1)}B</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-gray-600">CapEx to Revenue</span>
                  <span className="font-medium">{latest.capExToRev?.toFixed(2)}%</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default MicrosoftDashboard;