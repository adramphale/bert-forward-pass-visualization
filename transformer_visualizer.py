import torch
from transformers import BertTokenizer, BertModel
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List

class TransformerVisualizer:
    def __init__(self, model_name='bert-base-uncased'):
        """Initialize the transformer model and tokenizer"""
        print(f"Loading model: {model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name,
                                               output_attentions=True,
                                               output_hidden_states=True)  # Added this line
        self.model.eval()  # Set to evaluation mode

    def tokenize_sentence(self, sentence: str) -> Dict:
        """Tokenize the input sentence"""
        print(f"Tokenizing sentence: '{sentence}'")

        # Tokenize with return_tensors for PyTorch
        inputs = self.tokenizer(
            sentence,
            return_tensors='pt',
            truncation=True,
            padding=True
        )

        # Get token strings for better understanding
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

        print(f"Tokenized output shape: {inputs['input_ids'].shape}")
        print(f"Tokens: {tokens}")
        print(f"Input IDs: {inputs['input_ids'].tolist()[0]}")
        print(f"Attention Mask: {inputs['attention_mask'].tolist()[0]}")

        return inputs, tokens

    def forward_pass(self, inputs: Dict) -> Dict:
        """Perform forward pass through the model"""
        print("\nPerforming forward pass...")

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Extract all outputs
        last_hidden_state = outputs.last_hidden_state
        pooler_output = outputs.pooler_output
        hidden_states = outputs.hidden_states
        attentions = outputs.attentions

        print(f"Last hidden state shape: {last_hidden_state.shape}")
        print(f"Pooler output shape: {pooler_output.shape}")
        print(f"Number of hidden states: {len(hidden_states) if hidden_states is not None else 0}")
        print(f"Number of attention layers: {len(attentions) if attentions is not None else 0}")

        if attentions is not None:
            print(f"Attention tensor shape: {attentions[0].shape}")
        else:
            print("Attention tensors: None")

        if hidden_states is not None:
            print(f"Hidden states shape: {hidden_states[0].shape}")
        else:
            print("Hidden states: None")

        return {
            'last_hidden_state': last_hidden_state,
            'pooler_output': pooler_output,
            'hidden_states': hidden_states,
            'attentions': attentions
        }

    def plot_attention_heads(self, attention_weights, tokens, layer_idx=0):
        """Plot attention heads using matplotlib"""
        if attention_weights is None:
            print("No attention weights available!")
            return

        print(f"\nPlotting attention heads for layer {layer_idx}...")

        attention = attention_weights[layer_idx].squeeze(0)  # Remove batch dimension

        num_heads = attention.shape[0]
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle(f'Attention Patterns - Layer {layer_idx}', fontsize=16)

        for i, ax in enumerate(axes.flat):
            if i < num_heads:
                # Plot attention for this head
                im = ax.imshow(attention[i].numpy(), cmap='viridis', aspect='auto')
                ax.set_title(f'Head {i+1}')
                ax.set_xticks(range(len(tokens)))
                ax.set_xticklabels(tokens, rotation=45)
                ax.set_yticks(range(len(tokens)))
                ax.set_yticklabels(tokens)

                # Add colorbar
                plt.colorbar(im, ax=ax)
            else:
                ax.axis('off')

        plt.tight_layout()
        plt.show()

    def plot_hidden_state_statistics(self, hidden_states: List[torch.Tensor], tokens: List[str]):
        """Plot statistics of hidden states across layers"""
        if hidden_states is None:
            print("No hidden states available!")
            return None

        print("\nAnalyzing hidden states...")

        # Calculate statistics for each layer
        layer_stats = []
        for i, layer_state in enumerate(hidden_states):
            # Convert to numpy for easier manipulation
            state_np = layer_state.squeeze(0).numpy()

            stats = {
                'layer': i,
                'mean': np.mean(state_np),
                'std': np.std(state_np),
                'min': np.min(state_np),
                'max': np.max(state_np),
                'shape': state_np.shape
            }
            layer_stats.append(stats)

        # Plot statistics
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Hidden State Statistics Across Layers', fontsize=16)

        # Mean values
        axes[0, 0].plot([s['layer'] for s in layer_stats], [s['mean'] for s in layer_stats])
        axes[0, 0].set_title('Mean Values')
        axes[0, 0].set_xlabel('Layer')
        axes[0, 0].set_ylabel('Mean')

        # Standard deviation
        axes[0, 1].plot([s['layer'] for s in layer_stats], [s['std'] for s in layer_stats])
        axes[0, 1].set_title('Standard Deviation')
        axes[0, 1].set_xlabel('Layer')
        axes[0, 1].set_ylabel('Std Dev')

        # Min values
        axes[1, 0].plot([s['layer'] for s in layer_stats], [s['min'] for s in layer_stats])
        axes[1, 0].set_title('Minimum Values')
        axes[1, 0].set_xlabel('Layer')
        axes[1, 0].set_ylabel('Min')

        # Max values
        axes[1, 1].plot([s['layer'] for s in layer_stats], [s['max'] for s in layer_stats])
        axes[1, 1].set_title('Maximum Values')
        axes[1, 1].set_xlabel('Layer')
        axes[1, 1].set_ylabel('Max')

        plt.tight_layout()
        plt.show()

        return layer_stats

    def analyze_token_embeddings(self, hidden_states: List[torch.Tensor], tokens: List[str], layer_idx: int = -1):
        """Analyze token embeddings from a specific layer"""
        if hidden_states is None:
            print("No hidden states available!")
            return None

        print(f"\nAnalyzing token embeddings from layer {layer_idx}...")

        # Get embeddings from specified layer
        embeddings = hidden_states[layer_idx].squeeze(0)  # Remove batch dimension

        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Number of tokens: {len(tokens)}")

        # Calculate cosine similarity between tokens
        from sklearn.metrics.pairwise import cosine_similarity

        similarity_matrix = cosine_similarity(embeddings.numpy())

        # Plot similarity matrix
        plt.figure(figsize=(10, 8))
        plt.imshow(similarity_matrix, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Cosine Similarity')
        plt.title(f'Token Similarity Matrix (Layer {layer_idx})')
        plt.xticks(range(len(tokens)), tokens, rotation=45)
        plt.yticks(range(len(tokens)), tokens)
        plt.tight_layout()
        plt.show()

        return similarity_matrix

def main():
    """Main function to run the complete analysis"""

    # Initialize the visualizer
    visualizer = TransformerVisualizer('bert-base-uncased')

    # Input sentence
    sentence = "Transformers are amazing!"

    # Step 1: Tokenization
    inputs, tokens = visualizer.tokenize_sentence(sentence)

    # Step 2: Forward pass
    outputs = visualizer.forward_pass(inputs)

    # Step 3: Visualize attention with matplotlib
    print("\n" + "="*50)
    print("ATTENTION VISUALIZATION")
    print("="*50)
    visualizer.plot_attention_heads(outputs['attentions'], tokens, layer_idx=0)

    # Step 4: Analyze hidden states
    print("\n" + "="*50)
    print("HIDDEN STATE ANALYSIS")
    print("="*50)
    layer_stats = visualizer.plot_hidden_state_statistics(outputs['hidden_states'], tokens)

    # Step 5: Analyze token embeddings (only if hidden states are available)
    if outputs['hidden_states'] is not None:
        print("\n" + "="*50)
        print("TOKEN EMBEDDING ANALYSIS")
        print("="*50)
        similarity_matrix = visualizer.analyze_token_embeddings(outputs['hidden_states'], tokens)

    # Print detailed documentation
    print("\n" + "="*80)
    print("DATA FLOW DOCUMENTATION")
    print("="*80)
    print("1. TOKENIZATION:")
    print(f"   - Input: '{sentence}'")
    print(f"   - Output: {len(tokens)} tokens")
    print(f"   - Special tokens: [CLS] at start, [SEP] at end")
    print(f"   - Token IDs: {inputs['input_ids'].tolist()[0]}")

    print("\n2. FORWARD PASS:")
    print(f"   - Input shape: {inputs['input_ids'].shape}")
    print(f"   - Last hidden state shape: {outputs['last_hidden_state'].shape}")

    if outputs['hidden_states'] is not None:
        print(f"   - Hidden states: {len(outputs['hidden_states'])} layers")
        print(f"   - Each hidden state shape: {outputs['hidden_states'][0].shape}")

    if outputs['attentions'] is not None:
        print(f"   - Attention layers: {len(outputs['attentions'])}")
        print(f"   - Attention shape per layer: {outputs['attentions'][0].shape}")

    print("   - Data flow: Input → Embedding → 12 Transformer Layers → Output")

    print("\n3. LAYER ARCHITECTURE:")
    print("   - Embedding layer: Token + Position + Segment embeddings")
    print("   - 12 Transformer layers, each with:")
    print("     * Multi-head self-attention (12 heads)")
    print("     * Layer normalization")
    print("     * Feed-forward network")
    print("     * Residual connections")

    print("\n4. TENSOR SHAPES:")
    print(f"   - Input IDs: {inputs['input_ids'].shape} (batch_size, sequence_length)")
    print(f"   - Attention Mask: {inputs['attention_mask'].shape}")

    if outputs['hidden_states'] is not None:
        print(f"   - Hidden States: List of {len(outputs['hidden_states'])} tensors")
        print(f"     Each: (batch_size, sequence_length, hidden_size=768)")

    if outputs['attentions'] is not None:
        print(f"   - Attention Weights: List of {len(outputs['attentions'])} tensors")
        print(f"     Each: (batch_size, num_heads=12, sequence_length, sequence_length)")

if __name__ == "__main__":
    main()