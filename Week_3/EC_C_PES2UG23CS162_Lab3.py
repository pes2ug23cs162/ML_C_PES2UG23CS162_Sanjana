# lab.py
import torch

def get_entropy_of_dataset(tensor: torch.Tensor):
    """
    Calculate the entropy of the entire dataset.
    Formula: Entropy = -Σ(p_i * log2(p_i)) where p_i is the probability of class i

    Args:
        tensor (torch.Tensor): Input dataset as a tensor, where the last column is the target.

    Returns:
        float: Entropy of the dataset.
    """
    # TODO: Implement this function
    target_vals=[t[-1].item() for t in tensor]
    unique_classes=set(target_vals)
    
    class_probs =[]
    total_samples =len(target_vals)
    for cls in unique_classes:
        count_cls=target_vals.count(cls)
        class_probs.append(count_cls / total_samples)
        
    entropy_value=-(torch.sum(torch.tensor(class_probs)*torch.log2(torch.tensor(class_probs))))
    return entropy_value.item()
    raise NotImplementedError


def get_avg_info_of_attribute(tensor: torch.Tensor, attribute: int):
    """
    Calculate the average information (weighted entropy) of an attribute.
    Formula: Avg_Info = Σ((|S_v|/|S|) * Entropy(S_v)) where S_v is subset with attribute value v.

    Args:
        tensor (torch.Tensor): Input dataset as a tensor.
        attribute (int): Index of the attribute column.

    Returns:
        float: Average information of the attribute.
    """
    # TODO: Implement this function
    attribute_values=[t[attribute].item() for t in tensor]
    unique_vals=set(attribute_values)
    total_len=len(attribute_values)
    
    weighted_entropy=0.0
    for val in unique_vals:
        subset =torch.stack([t for t in tensor if t[attribute].item() ==val]) if len(tensor) >0 else torch.tensor([])
        subset_entropy=get_entropy_of_dataset(subset)
        weight=len(subset)/total_len
        weighted_entropy+=weight*subset_entropy
    return weighted_entropy
    raise NotImplementedError


def get_information_gain(tensor: torch.Tensor, attribute: int):
    """
    Calculate Information Gain for an attribute.
    Formula: Information_Gain = Entropy(S) - Avg_Info(attribute)

    Args:
        tensor (torch.Tensor): Input dataset as a tensor.
        attribute (int): Index of the attribute column.

    Returns:
        float: Information gain for the attribute (rounded to 4 decimals).
    """
    # TODO: Implement this function
    dataset_entropy=get_entropy_of_dataset(tensor)
    avg_info=get_avg_info_of_attribute(tensor, attribute)
    info_gain=dataset_entropy-avg_info
    return round(info_gain,4)
    raise NotImplementedError


def get_selected_attribute(tensor: torch.Tensor):
    """
    Select the best attribute based on highest information gain.

    Returns a tuple with:
    1. Dictionary mapping attribute indices to their information gains
    2. Index of the attribute with highest information gain
    
    Example: ({0: 0.123, 1: 0.768, 2: 1.23}, 2)

    Args:
        tensor (torch.Tensor): Input dataset as a tensor.

    Returns:
        tuple: (dict of attribute:index -> information gain, index of best attribute)
    """
    # TODO: Implement this function
    num_attrs = tensor.size(1) - 1  
    gainInfo_dictionary = {}
    
    for i in range(num_attrs):
        gainInfo_dictionary [i] = get_information_gain(tensor, i)
        
    max_gain = max(gainInfo_dictionary.values()) if gainInfo_dictionary else 0
    best_attr = next(k for k, v in gainInfo_dictionary.items() if v == max_gain) if gainInfo_dictionary else -1
    
    return (gainInfo_dictionary, best_attr)
    raise NotImplementedError
