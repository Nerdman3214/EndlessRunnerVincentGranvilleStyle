"""
Real-time training visualization
Vincent Granville style: minimal dependencies, maximum clarity.
"""

import matplotlib.pyplot as plt

plt.ion()  # Interactive mode


def plot(scores, mean_scores):
    """Plot training progress - scores and rolling mean."""
    plt.clf()
    plt.title('Training Progress')
    plt.xlabel('Games')
    plt.ylabel('Score')
    
    # Dual plot: individual scores + mean
    plt.plot(scores, label='Score', color='#2196F3', alpha=0.7)
    plt.plot(mean_scores, label='Mean (100 games)',
             color='#FF9800', linewidth=2)
    
    plt.ylim(ymin=0)
    plt.legend(loc='upper left')
    
    # Current values as text
    if len(scores) > 0:
        plt.text(len(scores) - 1, scores[-1],
                 f'{scores[-1]:.0f}',
                 fontsize=10,
                 verticalalignment='bottom')
    
    if len(mean_scores) > 0:
        plt.text(len(mean_scores) - 1, mean_scores[-1],
                 f'{mean_scores[-1]:.1f}',
                 fontsize=10,
                 verticalalignment='top')
    
    plt.pause(0.001)


def save_plot(scores, mean_scores, filename='training_plot.png'):
    """Save final training plot to file."""
    plt.figure(figsize=(10, 6))
    plt.title('Final Training Results')
    plt.xlabel('Games')
    plt.ylabel('Score')
    
    plt.plot(scores, label='Score', color='#2196F3', alpha=0.7)
    plt.plot(mean_scores, label='Mean (100 games)',
             color='#FF9800', linewidth=2)
    
    plt.ylim(ymin=0)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Plot → {filename}")
    plt.close()
