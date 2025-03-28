from typing import List
from sentence_transformers import SentenceTransformer, util
import numpy as np
import litellm
import colorama
from loguru import logger

class PromptPerturbationSaliency:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the saliency calculator with a SentenceBERT model.
        
        :param model_name: Name of the SentenceBERT model to use
        """
        self.model = SentenceTransformer(model_name)
    
    def calculate_token_saliency(self, 
                                  prompt: str, 
                                  mask_token: str = '[MASK]') -> List[float]:
        """
        Calculate saliency scores for each token in the prompt by masking.
        
        :param prompt: Original input prompt
        :param mask_token: Token used for masking
        :return: List of saliency scores for each token
        """
        # Tokenize the prompt
        tokens = prompt.split()
        
        # Baseline output embedding
        base_output_emb = self._get_output_embedding(prompt)
        
        # Calculate saliency for each token
        saliency_scores = []
        for j in range(len(tokens)):
            # Create perturbed prompt by masking the jth token
            perturbed_tokens = tokens.copy()
            perturbed_tokens[j] = mask_token
            perturbed_prompt = ' '.join(perturbed_tokens)
            
            # Get output embedding for perturbed prompt
            perturbed_output_emb = self._get_output_embedding(perturbed_prompt)
            
            # Calculate similarity and saliency
            similarity = util.pytorch_cos_sim(base_output_emb, perturbed_output_emb).item()
            saliency_score = 1 - similarity
            saliency_scores.append(saliency_score)
        
        return saliency_scores
    
    def _get_output_embedding(self, prompt: str) -> np.ndarray:
        """
        Get the embedding for the output.
        
        :param prompt: Input prompt
        :return: Embedding of the output
        """
        # Mock function to simulate model output generation
        def model_inference(prompt):
            logger.info(f"Prompt: {prompt}")
            response = litellm.completion(
                model="ollama/gemma3:latest",
                # model="ollama/phi4:latest",
                api_base="http://localhost:11434",
                # model='openai/gpt-4o',
                messages=[{ "role": "user", "content": prompt }])
            logger.info(f"Response: {response.choices[0].message.content}")
            return response.choices[0].message.content
        
        # Generate output
        output = model_inference(prompt)
        
        # Embed the output
        return self.model.encode(output, convert_to_tensor=True)

def visualize_saliency(prompt: str, saliency_scores: List[float], normalize: bool = False):
    """
    Visualize saliency scores for tokens in a prompt using a color gradient.
    
    Args:
        prompt (str): The original input prompt
        saliency_scores (list): List of saliency scores corresponding to each token
    """
    # Initialize colorama
    colorama.init(autoreset=True)
    
    # Tokenize the prompt (assuming simple whitespace splitting)
    tokens = prompt.split()
    
    # Ensure saliency scores match the number of tokens
    assert len(tokens) == len(saliency_scores), \
        "Number of tokens must match number of saliency scores"
    
    # Create a color gradient from blue (low saliency) to red (high saliency)
    def get_color_for_saliency(score):
        # Clamp score between 0 and 1
        score = max(0, min(1, score))
        
        # Use colorama's Fore (foreground) colors
        if score < 0.2:
            return colorama.Fore.BLUE
        elif score < 0.4:
            return colorama.Fore.CYAN
        elif score < 0.6:
            return colorama.Fore.GREEN
        elif score < 0.8:
            return colorama.Fore.YELLOW
        else:
            return colorama.Fore.RED
    
    if normalize:
        saliency_scores = (saliency_scores-np.min(saliency_scores))/np.max(saliency_scores)

    # Colorize each token based on its saliency score
    colored_tokens = []
    for token, score in zip(tokens, saliency_scores):
        # Get color based on saliency
        color = get_color_for_saliency(score)
        
        # Apply color and bright style
        colored_token = f"{color}{colorama.Style.BRIGHT}{token}{colorama.Style.RESET_ALL}"
        colored_tokens.append(colored_token)
    
    # Combine and print the colored tokens
    colored_prompt = " ".join(colored_tokens)
    print(colored_prompt, "\n")

def show_saliency_scale():
    scores = np.array(range(10))/10
    prompt = " ".join([str(i) for i in scores])
    visualize_saliency(prompt, scores)

# Example usage
def main():
    # Initialize the saliency calculator
    saliency_calculator = PromptPerturbationSaliency()
    
    # Example prompt
    # prompt = "Tell me about the history of artificial intelligence"
    # prompt = "Who was Pythagoras? Please answer in at most two sentences."
    # prompt = "Who was Pythagoras?"
    # prompt = "The opposite of 'small' is: (answer with one word)"
    prompt = "List the capital city and its location of the following countries : China , USA , Canada and Japan ."

    # Calculate token-wise saliency
    saliency_scores = saliency_calculator.calculate_token_saliency(prompt)

    # Print results
    for token, score in zip(prompt.split(), saliency_scores):
        logger.info(f"Token: {token} => Score: {score:.4f}")

    ### ADD A GRADIENT OF COLORS
    print("\n-= Color scale for saliency scores =-")
    show_saliency_scale()

    # visualize plain saliency scores
    print("-= Saliency visualization =-")
    visualize_saliency(prompt, saliency_scores)

    # visualize normalized saliency scores
    print("-= Saliency visualization (normalized) =-")
    visualize_saliency(prompt, saliency_scores, normalize=True)

if __name__ == "__main__":
    main()