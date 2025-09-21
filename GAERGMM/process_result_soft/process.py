input_file = 'Krogan_OHPIN_result.txt'
output_file = 'Krogan_OHPIN_result_processed.txt'

with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
    complex_lines = []
    for line in infile:
        if line.startswith('Complex'):
            if complex_lines:
                outfile.write(' '.join(complex_lines) + '\n')
                complex_lines = []
            outfile.write(line.strip() + ' ')
        else:
            complex_lines.append(line.strip())
    if complex_lines:
        outfile.write(' '.join(complex_lines) + '\n')

print(f'Processed file saved to {output_file}')