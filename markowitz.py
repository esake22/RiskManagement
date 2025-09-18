import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import warnings

warnings.filterwarnings('ignore')


class PortfolioAnalyzer:
    def __init__(self, scenarios, probabilities, returns, risk_free_rate):
        """
        Initialize the portfolio analyzer

        Parameters:
        scenarios: list of scenario names
        probabilities: list of probabilities for each scenario
        returns: 2D array/list where returns[i][j] = return of security j in scenario i
        risk_free_rate: risk-free rate
        """
        self.scenarios = scenarios
        self.probabilities = np.array(probabilities)
        self.returns = np.array(returns)  # scenarios x securities
        self.risk_free_rate = risk_free_rate
        self.n_securities = self.returns.shape[1]
        self.n_scenarios = self.returns.shape[0]

        # Calculate basic statistics
        self.expected_returns = self._calculate_expected_returns()
        self.covariance_matrix = self._calculate_covariance_matrix()
        self.correlation_matrix = self._calculate_correlation_matrix()

    def _calculate_expected_returns(self):
        """Calculate expected returns for each security"""
        return np.sum(self.probabilities[:, np.newaxis] * self.returns, axis=0)

    def _calculate_covariance_matrix(self):
        """Calculate covariance matrix"""
        n = self.n_securities
        cov_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                deviations_i = self.returns[:, i] - self.expected_returns[i]
                deviations_j = self.returns[:, j] - self.expected_returns[j]
                cov_matrix[i, j] = np.sum(self.probabilities * deviations_i * deviations_j)

        return cov_matrix

    def _calculate_correlation_matrix(self):
        """Calculate correlation matrix"""
        std_devs = np.sqrt(np.diag(self.covariance_matrix))
        corr_matrix = self.covariance_matrix / np.outer(std_devs, std_devs)
        return corr_matrix

    def portfolio_stats(self, weights):
        """Calculate portfolio expected return and variance"""
        weights = np.array(weights)
        expected_return = np.sum(weights * self.expected_returns)
        variance = np.dot(weights.T, np.dot(self.covariance_matrix, weights))
        return expected_return, variance

    def find_minimum_variance_portfolio(self):
        """Find the minimum variance portfolio"""

        def objective(weights):
            _, variance = self.portfolio_stats(weights)
            return variance

        # Constraints: weights sum to 1
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

        # Initial guess: equal weights
        x0 = np.ones(self.n_securities) / self.n_securities

        result = minimize(objective, x0, method='SLSQP', constraints=constraints)

        if result.success:
            mvp_weights = result.x
            mvp_return, mvp_variance = self.portfolio_stats(mvp_weights)
            return mvp_weights, mvp_return, np.sqrt(mvp_variance)
        else:
            raise ValueError("Optimization failed for minimum variance portfolio")

    def find_optimal_portfolio(self):
        """Find the optimal (tangency) portfolio that maximizes Sharpe ratio"""

        def objective(weights):
            expected_return, variance = self.portfolio_stats(weights)
            if variance <= 0:
                return -np.inf
            sharpe_ratio = (expected_return - self.risk_free_rate) / np.sqrt(variance)
            return -sharpe_ratio  # Minimize negative Sharpe ratio

        # Constraints: weights sum to 1
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

        # Initial guess: equal weights
        x0 = np.ones(self.n_securities) / self.n_securities

        result = minimize(objective, x0, method='SLSQP', constraints=constraints)

        if result.success:
            opt_weights = result.x
            opt_return, opt_variance = self.portfolio_stats(opt_weights)
            return opt_weights, opt_return, np.sqrt(opt_variance)
        else:
            raise ValueError("Optimization failed for optimal portfolio")

    def efficient_frontier_weights(self, weight_ranges=None):
        """Generate weights for efficient frontier"""
        if weight_ranges is None and self.n_securities == 2:
            # Default for 2 securities: weight of first security from -0.3 to 1.3
            weights_security_1 = np.arange(-0.3, 1.31, 0.1)
            weights = []
            for w1 in weights_security_1:
                w2 = 1 - w1
                weights.append([w1, w2])
            return np.array(weights)
        elif weight_ranges:
            # Custom weight ranges provided
            return weight_ranges
        else:
            # For more than 2 securities, generate efficient frontier points
            return self._generate_efficient_frontier_points()

    def _generate_efficient_frontier_points(self, n_points=50):
        """Generate efficient frontier points for multiple securities"""
        # Find minimum and maximum possible returns
        min_return = np.min(self.expected_returns)
        max_return = np.max(self.expected_returns)

        target_returns = np.linspace(min_return, max_return, n_points)
        efficient_weights = []

        for target_return in target_returns:
            try:
                def objective(weights):
                    _, variance = self.portfolio_stats(weights)
                    return variance

                constraints = [
                    {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # weights sum to 1
                    {'type': 'eq', 'fun': lambda x: np.sum(x * self.expected_returns) - target_return}  # target return
                ]

                x0 = np.ones(self.n_securities) / self.n_securities
                result = minimize(objective, x0, method='SLSQP', constraints=constraints)

                if result.success:
                    efficient_weights.append(result.x)

            except:
                continue

        return np.array(efficient_weights)

    def capital_allocation_line(self, sigma_range):
        """Calculate CAL points given standard deviation range"""
        _, opt_return, opt_std = self.find_optimal_portfolio()
        sharpe_ratio = (opt_return - self.risk_free_rate) / opt_std

        cal_returns = self.risk_free_rate + sharpe_ratio * sigma_range
        return cal_returns

    def plot_portfolio_analysis(self, save_path=None):
        """Create the complete portfolio analysis plot"""
        plt.figure(figsize=(12, 9))


        # Generate efficient frontier
        weights_array = self.efficient_frontier_weights()

        returns_list = []
        std_devs_list = []

        for weights in weights_array:
            expected_return, variance = self.portfolio_stats(weights)
            returns_list.append(expected_return)
            std_devs_list.append(np.sqrt(variance))

        # Plot efficient frontier (hyperbola)
        std_devs = np.array(std_devs_list)
        returns = np.array(returns_list)

        # Filter out invalid points
        valid_indices = (std_devs >= 0) & (returns >= 0) & (std_devs <= 0.20) & (returns <= 0.15)
        std_devs_valid = std_devs[valid_indices]
        returns_valid = returns[valid_indices]

        plt.plot(std_devs_valid, returns_valid, 'b-', linewidth=2, label='Efficient Frontier', alpha=0.7)
        plt.scatter(std_devs_valid, returns_valid, c='blue', s=20, alpha=0.6)

        # Find and plot key portfolios
        mvp_weights, mvp_return, mvp_std = self.find_minimum_variance_portfolio()
        opt_weights, opt_return, opt_std = self.find_optimal_portfolio()

        # Plot minimum variance portfolio
        plt.scatter(mvp_std, mvp_return, color='green', s=100, marker='s',
                    label=f'Min Variance Portfolio\n(σ={mvp_std:.3f}, E[R]={mvp_return:.3f})', zorder=5)

        # Plot optimal portfolio
        plt.scatter(opt_std, opt_return, color='red', s=100, marker='*',
                    label=f'Optimal Portfolio\n(σ={opt_std:.3f}, E[R]={opt_return:.3f})', zorder=5)

        # Plot individual securities
        # for i in range(self.n_securities):
        #     sec_std = np.sqrt(self.covariance_matrix[i, i])
        #     sec_return = self.expected_returns[i]
        #     plt.scatter(sec_std, sec_return, s=80, marker='v',
        #                 label=f'Security {i + 1}\n(σ={sec_std:.3f}, E[R]={sec_return:.3f})')

        # Plot Capital Allocation Line
        sigma_range = np.linspace(0, 0.20, 100)
        cal_returns = self.capital_allocation_line(sigma_range)

        # Only plot CAL points within our range
        valid_cal = (cal_returns >= 0) & (cal_returns <= 0.15)
        plt.plot(sigma_range[valid_cal], cal_returns[valid_cal], 'r--',
                 linewidth=2, label='Capital Allocation Line', alpha=0.8)

        # Plot risk-free rate
        plt.scatter(0, self.risk_free_rate, color='black', s=80, marker='D',
                    label=f'Risk-Free Rate\n(E[R]={self.risk_free_rate:.3f})', zorder=5)

        # Formatting
        plt.xlabel('Standard Deviation (σp)', fontsize=12, fontweight='bold')
        plt.ylabel('Expected Return E[Rp]', fontsize=12, fontweight='bold')
        plt.title('Portfolio Analysis: Efficient Frontier and Capital Allocation Line',
                  fontsize=20, fontweight='bold', pad=15)

        # Set axis ranges and ticks
        plt.xlim(0, 0.20)
        plt.ylim(0, 0.15)
        plt.xticks(np.arange(0, 0.21, 0.01))
        plt.yticks(np.arange(0, 0.16, 0.01))

        # Format ticks as percentages
        plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0%}'))
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, p: f'{y:.0%}'))

        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='best')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_input_summary(self, figsize=(14, 8)):
        """Create a visual summary of input data alongside key results"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Portfolio Input Data & Key Results Summary', fontsize=16, fontweight='bold')

        # 1. Returns Matrix Table (Top Left)
        returns_df = pd.DataFrame(self.returns.T,
                                  columns=self.scenarios,
                                  index=[f'Security {i + 1}' for i in range(self.n_securities)])

        # Create table
        ax1.axis('tight')
        ax1.axis('off')
        table1 = ax1.table(cellText=returns_df.round(4).values,
                           rowLabels=returns_df.index,
                           colLabels=returns_df.columns,
                           cellLoc='center',
                           loc='center')
        table1.auto_set_font_size(False)
        table1.set_fontsize(9)
        table1.scale(1, 2)

        # Style the header
        for i in range(len(returns_df.columns)):
            table1[(0, i)].set_facecolor('#4CAF50')
            table1[(0, i)].set_text_props(weight='bold', color='white')

        # Style row labels
        for i in range(len(returns_df.index)):
            table1[(i + 1, -1)].set_facecolor('#E8F5E8')
            table1[(i + 1, -1)].set_text_props(weight='bold')

        ax1.set_title('Returns Matrix', fontweight='bold', pad=20)

        # 2. Probabilities Chart (Top Right)
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.scenarios)))
        bars = ax2.bar(self.scenarios, self.probabilities, color=colors, alpha=0.8)
        ax2.set_ylabel('Probability', fontweight='bold')
        ax2.set_title('Scenario Probabilities', fontweight='bold')
        ax2.set_ylim(0, max(self.probabilities) * 1.1)

        # Add value labels on bars
        for bar, prob in zip(bars, self.probabilities):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{prob:.3f}', ha='center', va='bottom', fontweight='bold')

        ax2.grid(True, alpha=0.3, axis='y')

        # 3. Expected Returns & Risk (Bottom Left)
        securities = [f'Security {i + 1}' for i in range(self.n_securities)]
        std_devs = [np.sqrt(self.covariance_matrix[i, i]) for i in range(self.n_securities)]

        colors = plt.cm.viridis(np.linspace(0, 1, self.n_securities))
        bars = ax3.bar(securities, self.expected_returns, color=colors, alpha=0.8, label='Expected Return')

        # Add secondary axis for standard deviation
        ax3_twin = ax3.twinx()
        line = ax3_twin.plot(securities, std_devs, 'ro-', linewidth=2, markersize=8, label='Std Dev')

        ax3.set_ylabel('Expected Return', fontweight='bold', color='blue')
        ax3_twin.set_ylabel('Standard Deviation', fontweight='bold', color='red')
        ax3.set_title('Securities: Expected Return & Risk', fontweight='bold')

        # Add value labels
        for bar, ret in zip(bars, self.expected_returns):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(self.expected_returns) * 0.01,
                     f'{ret:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

        for i, std in enumerate(std_devs):
            ax3_twin.text(i, std + max(std_devs) * 0.02, f'{std:.3f}', ha='center', va='bottom',
                          fontweight='bold', fontsize=8, color='red')

        ax3.grid(True, alpha=0.3)

        # 4. Portfolio Comparison (Bottom Right)
        mvp_weights, mvp_return, mvp_std = self.find_minimum_variance_portfolio()
        opt_weights, opt_return, opt_std = self.find_optimal_portfolio()

        portfolio_data = {
            'Portfolio': ['Min Variance', 'Optimal', f'Risk-Free'],
            'Expected Return': [mvp_return, opt_return, self.risk_free_rate],
            'Std Deviation': [mvp_std, opt_std, 0],
            'Sharpe Ratio': [
                (mvp_return - self.risk_free_rate) / mvp_std if mvp_std > 0 else 0,
                (opt_return - self.risk_free_rate) / opt_std if opt_std > 0 else 0,
                0
            ]
        }

        portfolio_df = pd.DataFrame(portfolio_data)

        # Create comparison table
        ax4.axis('tight')
        ax4.axis('off')
        table2 = ax4.table(cellText=portfolio_df.round(4).values,
                           colLabels=portfolio_df.columns,
                           cellLoc='center',
                           loc='center')
        table2.auto_set_font_size(False)
        table2.set_fontsize(9)
        table2.scale(1, 2)

        # Color code the table
        colors_portfolios = ['#FFE0E0', '#E0FFE0', '#E0E0FF']  # Light colors for each portfolio
        for i in range(len(portfolio_df)):
            for j in range(len(portfolio_df.columns)):
                table2[(i + 1, j)].set_facecolor(colors_portfolios[i])

        # Style header
        for j in range(len(portfolio_df.columns)):
            table2[(0, j)].set_facecolor('#FF9800')
            table2[(0, j)].set_text_props(weight='bold', color='white')

        ax4.set_title('Key Portfolios Comparison', fontweight='bold', pad=20)

        plt.tight_layout()
        plt.show()

    def print_analysis(self):
        """Print detailed analysis results"""
        print("=== PORTFOLIO ANALYSIS RESULTS ===\n")

        print("Expected Returns:")
        for i, ret in enumerate(self.expected_returns):
            print(f"  Security {i + 1}: {ret:.4f} ({ret:.2%})")

        print(f"\nRisk-free rate: {self.risk_free_rate:.4f} ({self.risk_free_rate:.2%})")

        print("\nStandard Deviations:")
        for i in range(self.n_securities):
            std = np.sqrt(self.covariance_matrix[i, i])
            print(f"  Security {i + 1}: {std:.4f} ({std:.2%})")

        print("\nCovariance Matrix:")
        print(pd.DataFrame(self.covariance_matrix,
                           columns=[f'Sec_{i + 1}' for i in range(self.n_securities)],
                           index=[f'Sec_{i + 1}' for i in range(self.n_securities)]).round(6))

        print("\nCorrelation Matrix:")
        print(pd.DataFrame(self.correlation_matrix,
                           columns=[f'Sec_{i + 1}' for i in range(self.n_securities)],
                           index=[f'Sec_{i + 1}' for i in range(self.n_securities)]).round(4))

        # Minimum variance portfolio
        mvp_weights, mvp_return, mvp_std = self.find_minimum_variance_portfolio()
        print(f"\nMinimum Variance Portfolio:")
        print(f"  Weights: {[f'{w:.4f}' for w in mvp_weights]}")
        print(f"  Expected Return: {mvp_return:.4f} ({mvp_return:.2%})")
        print(f"  Standard Deviation: {mvp_std:.4f} ({mvp_std:.2%})")

        # Optimal portfolio
        opt_weights, opt_return, opt_std = self.find_optimal_portfolio()
        sharpe_ratio = (opt_return - self.risk_free_rate) / opt_std
        print(f"\nOptimal Portfolio:")
        print(f"  Weights: {[f'{w:.4f}' for w in opt_weights]}")
        print(f"  Expected Return: {opt_return:.4f} ({opt_return:.2%})")
        print(f"  Standard Deviation: {opt_std:.4f} ({opt_std:.2%})")
        print(f"  Sharpe Ratio: {sharpe_ratio:.4f}")


def get_user_input():
    """Interactive function to get portfolio data from user"""
    print("=== PORTFOLIO ANALYSIS INPUT ===\n")

    # Get number of securities
    while True:
        try:
            n_securities = int(input("Enter the number of securities: "))
            if n_securities > 0:
                break
            else:
                print("Number of securities must be positive. Try again.")
        except ValueError:
            print("Please enter a valid integer. Try again.")

    # Get scenarios
    while True:
        scenarios_input = input("Enter scenarios separated by spaces (e.g., 'Recession Normal Boom'): ").strip()
        if scenarios_input:
            scenarios = scenarios_input.split()
            break
        else:
            print("Please enter at least one scenario. Try again.")

    n_scenarios = len(scenarios)
    print(f"You entered {n_scenarios} scenarios: {scenarios}")

    # Get probabilities
    while True:
        try:
            prob_input = input(
                f"Enter {n_scenarios} probabilities separated by spaces (as decimals, e.g., '0.3 0.4 0.3'): ").strip()
            probabilities = [float(x) for x in prob_input.split()]

            if len(probabilities) != n_scenarios:
                print(
                    f"Error: You need exactly {n_scenarios} probabilities, but entered {len(probabilities)}. Try again.")
                continue

            if any(p < 0 or p > 1 for p in probabilities):
                print("Error: Probabilities must be between 0 and 1. Try again.")
                continue

            prob_sum = sum(probabilities)
            if abs(prob_sum - 1.0) > 0.001:  # Allow small rounding errors
                print(f"Error: Probabilities must sum to 1.0, but sum to {prob_sum:.4f}. Try again.")
                continue

            break

        except ValueError:
            print("Error: Please enter valid decimal numbers separated by spaces. Try again.")

    # Get returns for each security in each scenario
    returns = []
    for i, scenario in enumerate(scenarios):
        while True:
            try:
                returns_input = input(
                    f"Enter returns for {n_securities} securities in '{scenario}' scenario (space-separated decimals, e.g., '-0.05 0.02'): ").strip()
                scenario_returns = [float(x) for x in returns_input.split()]

                if len(scenario_returns) != n_securities:
                    print(
                        f"Error: You need exactly {n_securities} returns, but entered {len(scenario_returns)}. Try again.")
                    continue

                returns.append(scenario_returns)
                break

            except ValueError:
                print("Error: Please enter valid decimal numbers separated by spaces. Try again.")

    # Get risk-free rate
    while True:
        try:
            risk_free_rate = float(input("Enter the risk-free rate (as decimal, e.g., '0.03'): "))
            break
        except ValueError:
            print("Error: Please enter a valid decimal number. Try again.")

    # Confirmation
    print("\n=== INPUT SUMMARY ===")
    print(f"Securities: {n_securities}")
    print(f"Scenarios: {scenarios}")
    print(f"Probabilities: {probabilities} (sum = {sum(probabilities):.4f})")
    print(f"Risk-free rate: {risk_free_rate}")
    print("\nReturns matrix:")
    for i, scenario in enumerate(scenarios):
        print(f"  {scenario}: {returns[i]}")

    confirm = input("\nIs this correct? (y/n): ").lower()
    if confirm != 'y':
        print("Starting over...")
        return get_user_input()

    return scenarios, probabilities, returns, risk_free_rate


def run_interactive_analysis():
    """Run the complete portfolio analysis with user input"""
    try:
        # Get user input
        scenarios, probabilities, returns, risk_free_rate = get_user_input()

        # Create analyzer
        print("\n=== RUNNING ANALYSIS ===")
        analyzer = PortfolioAnalyzer(scenarios, probabilities, returns, risk_free_rate)

        # Print detailed analysis
        analyzer.print_analysis()

        # Create input summary visualization
        print("\nGenerating input summary...")
        analyzer.plot_input_summary()

        # Create and show plot
        print("\nGenerating plot...")
        analyzer.plot_portfolio_analysis()

        return analyzer

    except KeyboardInterrupt:
        print("\nAnalysis cancelled by user.")
        return None
    except Exception as e:
        print(f"\nError occurred: {e}")
        return None


# Example usage function (for testing with predefined data)
def example_usage():
    """Example with 2 securities and 3 scenarios"""

    # Example data (you can modify this)
    scenarios = ['Recession', 'Normal', 'Boom']
    probabilities = [0.3, 0.4, 0.3]

    # Returns matrix: [scenario][security]
    # Security 1 returns: [-0.05, 0.10, 0.25]
    # Security 2 returns: [0.02, 0.08, 0.12]
    returns = [
        [-0.05, 0.02],  # Recession
        [0.10, 0.08],  # Normal
        [0.25, 0.12]  # Boom
    ]

    risk_free_rate = 0.03

    # Create analyzer
    analyzer = PortfolioAnalyzer(scenarios, probabilities, returns, risk_free_rate)

    # Print detailed analysis
    analyzer.print_analysis()

    # Create input summary visualization
    analyzer.plot_input_summary()

    # Create and show plot
    analyzer.plot_portfolio_analysis()

    return analyzer

# Uncomment ONE of the lines below to run:
run_interactive_analysis()  # For interactive input
#example_usage()  # For example with predefined data