#!/bin/bash

# --- CONFIGURATION: Add your default strings here ---
DEFAULT_EXCLUSIONS=(
    ""
    "dev-db-cluster-01"
    "admin-user-account"
    "super-secret-service"
)

input_string="$1"

# Create a temporary file for matches
MATCHES_FILE=$(mktemp)

# 1. Detect IP-like patterns
echo "$input_string" | grep -Eo '[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}' >> "$MATCHES_FILE"

# 2. Detect "Gibberish" (6+ chars, mix of letters and numbers)
echo "$input_string" | grep -Eio '[a-z0-9]{6,}' | grep '[0-9]' | grep -i '[a-z]' >> "$MATCHES_FILE"

# 3. Add the Default Exclusions to the match list if they exist in the input
for excluded in "${DEFAULT_EXCLUSIONS[@]}"; do
    if [[ "$input_string" == *"$excluded"* ]]; then
        echo "$excluded" >> "$MATCHES_FILE"
    fi
done

# Initialize variables
body_text="$input_string"
private_data_json="{"
count=1

# Sort and uniq the matches to avoid double-processing
# We sort by length (descending) so we don't partially replace long strings 
# (e.g., replacing "secret123" before "secret12345")
sorted_matches=$(sort -u "$MATCHES_FILE" | awk '{ print length, $0 }' | sort -rn | cut -d" " -f2-)

while IFS= read -r secret; do
    [[ -z "$secret" ]] && continue

    placeholder="<PRIVATE_DATA_${count}>"
    
    # Use | as a delimiter in sed to handle secrets with slashes
    body_text=$(echo "$body_text" | sed "s|$secret|$placeholder|g")
    
    # Escape quotes for JSON compatibility
    escaped_secret=$(echo "$secret" | sed 's/"/\\"/g')
    private_data_json+="\"$placeholder\": \"$escaped_secret\","
    
    ((count++))
done <<< "$sorted_matches"

# Clean up
rm "$MATCHES_FILE"

# Finalize JSON
private_data_json="${private_data_json%,}}"
[[ "$private_data_json" == "{" ]] && private_data_json="{}"

# Output using jq
printf '%s' "$body_text" | jq -Rs --argjson private "$private_data_json" \
  '{body: ., private_data: $private}'
