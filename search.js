const fs = require('fs');
const path = require('path');
const natural = require('natural');

// Common stop words
const stopWords = new Set(['a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'were', 'will', 'with']);

// Function to clean text
function cleanText(text) {
    return text.toLowerCase()
        .replace(/[^\w\s]/g, '')  // Remove punctuation
        .split(/\s+/)
        .filter(word => word.length > 2 && !stopWords.has(word));
}

// Function to compute TF (Term Frequency)
function computeTF(words) {
    const tf = {};
    words.forEach(word => {
        tf[word] = (tf[word] || 0) + 1;
    });
    const total = words.length;
    for (let word in tf) {
        tf[word] = tf[word] / total;
    }
    return tf;
}

// Function to compute IDF (Inverse Document Frequency)
function computeIDF(allDocumentsWords) {
    const idf = {};
    const numDocs = allDocumentsWords.length;
    
    allDocumentsWords.forEach(words => {
        const uniqueWords = new Set(words);
        uniqueWords.forEach(word => {
            idf[word] = (idf[word] || 0) + 1;
        });
    });
    
    for (let word in idf) {
        idf[word] = Math.log(numDocs / idf[word]);
    }
    return idf;
}

// Function to compute TF-IDF for a single document
function computeTFIDF(tf, idf) {
    const tfidf = {};
    for (let word in tf) {
        tfidf[word] = tf[word] * (idf[word] || 0);
    }
    return tfidf;
}

// Function to load documents from folder
function loadDocuments(folderPath) {
    const files = fs.readdirSync(folderPath).filter(f => f.endsWith('.txt'));
    const documentsWords = [];
    const documentsNames = [];
    const documentsRaw = [];
    
    files.forEach(file => {
        const content = fs.readFileSync(path.join(folderPath, file), 'utf8');
        const cleanedWords = cleanText(content);
        documentsWords.push(cleanedWords);
        documentsNames.push(file);
        documentsRaw.push(content);
    });
    
    return { documentsWords, documentsNames, documentsRaw };
}

// Function to calculate Cosine Similarity between query and document
function cosineSimilarity(queryTFIDF, docTFIDF) {
    let dotProduct = 0;
    let queryNorm = 0;
    let docNorm = 0;
    
    // Calculate dot product
    for (let word in queryTFIDF) {
        dotProduct += queryTFIDF[word] * (docTFIDF[word] || 0);
        queryNorm += queryTFIDF[word] ** 2;
    }
    
    // Calculate document vector norm
    for (let word in docTFIDF) {
        docNorm += docTFIDF[word] ** 2;
    }
    
    queryNorm = Math.sqrt(queryNorm);
    docNorm = Math.sqrt(docNorm);
    
    if (queryNorm === 0 || docNorm === 0) return 0;
    return dotProduct / (queryNorm * docNorm);
}

// Main search function
function search(query, documentsWords, documentsNames, idf) {
    // Clean the query
    const queryWords = cleanText(query);
    if (queryWords.length === 0) return [];
    
    // Calculate TF-IDF for query
    const queryTF = computeTF(queryWords);
    const queryTFIDF = computeTFIDF(queryTF, idf);
    
    // Calculate similarity with each document
    const results = [];
    for (let i = 0; i < documentsWords.length; i++) {
        const docTF = computeTF(documentsWords[i]);
        const docTFIDF = computeTFIDF(docTF, idf);
        const similarity = cosineSimilarity(queryTFIDF, docTFIDF);
        
        if (similarity > 0) {
            results.push({
                document: documentsNames[i],
                score: similarity.toFixed(4),
                similarity: similarity
            });
        }
    }
    
    // Sort results from highest to lowest similarity
    results.sort((a, b) => b.similarity - a.similarity);
    return results;
}

// ===================== Main execution =====================
function main() {
    console.log("🔍 Loading documents...\n");
    
    // Load documents
    const { documentsWords, documentsNames, documentsRaw } = loadDocuments('./documents');
    
    if (documentsWords.length === 0) {
        console.log("❌ No .txt files found in 'documents' folder");
        return;
    }
    
    console.log(`✅ Loaded ${documentsWords.length} document(s):`);
    documentsNames.forEach(name => console.log(`   - ${name}`));
    
    // Calculate IDF
    const idf = computeIDF(documentsWords);
    
    // Interactive interface
    const readline = require('readline');
    const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout
    });
    
    console.log("\n" + "=".repeat(50));
    
    function askQuery() {
        rl.question("🔍 Enter search keywords (or 'exit' to quit): ", (query) => {
            if (query.toLowerCase() === 'exit') {
                console.log("👋 Goodbye!");
                rl.close();
                return;
            }
            
            if (query.trim() === '') {
                askQuery();
                return;
            }
            
            const results = search(query, documentsWords, documentsNames, idf);
            
            if (results.length === 0) {
                console.log("❌ No matching results found.\n");
            } else {
                console.log("\n📄 Results ranked by relevance:");
                results.forEach((result, index) => {
                    console.log(`${index + 1}. ${result.document} (Similarity: ${result.score})`);
                });
                console.log("");
            }
            
            askQuery();
        });
    }
    
    askQuery();
}

// Run the program
main();