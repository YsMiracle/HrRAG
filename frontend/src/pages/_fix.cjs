const fs = require('fs');
const c = fs.readFileSync('Chat.tsx', 'utf8');
const lines = c.split('\n');

// Find and fix lines 93-98 (0-indexed 92-97) - the broken regex
// Replace them with the correct single-line regex
const correctLine = "  result = result.replace(/(\\n\\s*[-*]\\s+[^\\n]+)\\n\\n+(\\s*[-*]\\s+)/g, '$1\\n$2');";

// Find the broken section
let startIdx = -1;
let endIdx = -1;
for (let i = 0; i < lines.length; i++) {
  if (lines[i].includes('result = result.replace(/g/(') || lines[i].includes("result = result.replace(/(")) {
    // Check if the next line has the broken pattern
    if (i + 4 < lines.length && lines[i+1].includes('\\s*[-*]') && lines[i+3].includes('+')) {
      startIdx = i;
      // Find the end - the line with $2');
      for (let j = i + 1; j < lines.length; j++) {
        if (lines[j].includes("$2');")) {
          endIdx = j;
          break;
        }
      }
      break;
    }
  }
}

if (startIdx >= 0 && endIdx >= 0) {
  console.log(`Fixing lines ${startIdx+1} to ${endIdx+1}`);
  console.log('Before:');
  for (let i = startIdx; i <= endIdx; i++) console.log(`  ${i+1}: ${JSON.stringify(lines[i])}`);
  
  // Replace the broken lines with the correct one
  lines.splice(startIdx, endIdx - startIdx + 1, correctLine);
  
  console.log('After:');
  console.log(`  ${startIdx+1}: ${JSON.stringify(lines[startIdx])}`);
  
  fs.writeFileSync('Chat.tsx', lines.join('\n'), 'utf8');
  console.log('Fixed!');
} else {
  console.log('Pattern not found. Searching for similar patterns...');
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].includes('result.replace')) {
      console.log(`Line ${i+1}: ${JSON.stringify(lines[i])}`);
    }
  }
}
