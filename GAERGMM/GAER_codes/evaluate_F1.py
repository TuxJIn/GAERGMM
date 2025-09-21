def read_community_results(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
        communities = [line.strip().split() for line in lines]
    return communities

def calculate_similarity(ground_truth, algorithm_result):
    intersection = len(set(ground_truth) & set(algorithm_result))**2
    os_score = intersection / (len(algorithm_result)*len(ground_truth))
    return os_score

def evaluate_matching(ground_truth_communities, algorithm_communities, threshold=0.2):
    p_matched_communities = 0
    r_matched_communities = 0
    total_algorithm_communities = len(algorithm_communities)

    for algorithm_result in algorithm_communities:
        for ground_truth in ground_truth_communities:
            similarity = calculate_similarity(ground_truth, algorithm_result)
            if similarity >= threshold:
                p_matched_communities += 1
                break
    # for algorithm_result in algorithm_communities:
    #     for ground_truth in ground_truth_communities:
    #         similarity = calculate_similarity(ground_truth, algorithm_result)
    #         if similarity >= threshold:
    #             r_matched_communities += 1

    for ground_truth in ground_truth_communities :
        for algorithm_result in algorithm_communities:
            similarity = calculate_similarity(ground_truth, algorithm_result)
            if similarity >= threshold:
                r_matched_communities += 1

    precision = p_matched_communities / total_algorithm_communities if total_algorithm_communities > 0 else 0
    recall = r_matched_communities / len(ground_truth_communities) if len(ground_truth_communities) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0

    return precision, recall, f1_score

def evaluate_communities(ground_truth_file, algorithm_result_file):
    ground_truth_communities = read_community_results(ground_truth_file)
    algorithm_communities = read_community_results(algorithm_result_file)
    precision, recall, f1_score = evaluate_matching(ground_truth_communities, algorithm_communities)
    return precision, recall, f1_score


# ground_truth_file = '../reference_complexes/CYC2008_complexes.txt'
# # ground_truth_file = '../reference_complexes/standardcomplexes2.txt'
# # algorithm_result_file = '../result_TXT/mcode_DIP_test.txt'
# # algorithm_result_file = '../result_TXT/DIP_GAER_output.txt'
# # algorithm_result_file = '../result_TXT/DIP_ELF.txt'
# # algorithm_result_file = '../result_TXT/MIPS_ELF.txt'
# algorithm_result_file = '../result_TXT/DPCMNE_DIP.txt'
# precision, recall, f1_score = evaluate_communities(ground_truth_file, algorithm_result_file)
# #
# print(f"Precision: {precision}")
# print(f"Recall: {recall}")
# print(f"F1 Score: {f1_score}")