#!/bin/bash

# Check for two arguments
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 '<ORIGINAL_JSON>' '<LLM_RESPONSE_STRING>'"
    exit 1
fi

json_mapping="$1"
new_string="$2"

# 1. Extract the keys and values from private_data into a format: KEY|VALUE
# We sort by key length (descending) to ensure <PRIVATE_DATA_10> 
# is replaced before <PRIVATE_DATA_1>.
map_data=$(echo "$json_mapping" | jq -r '.private_data | to_entries[] | "\(.key)|\(.value)"' | awk '{ print length, $0 }' | sort -rn | cut -d" " -f2-)

# 2. Start with the LLM's response
decoded_text="$new_string"

# 3. Loop through the mapping and swap placeholders for real data
while IFS="|" read -r key original_value; do
    [[ -z "$key" ]] && continue
    
    # Escape the placeholder key for sed (handles < > [ ] etc.)
    escaped_key=$(echo "$key" | sed 's/[^^]/[&]/g; s/\^/\\^/g')
    
    # Replace all instances of the placeholder with the original secret
    # Using | as a delimiter to avoid issues with slashes in secrets
    decoded_text=$(echo "$decoded_text" | sed "s|$escaped_key|$original_value|g")

done <<< "$map_data"

# Output the final decoded string
echo "$decoded_text"
