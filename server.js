const fs = require('fs');
const path = require('path');
const express = require('express');

const app = express();
const PORT = 3000;

// Serve static files from 'public' folder
app.use(express.static('public'));
app.use(express.json());

// Common stop words
const stopWords = new Set(['a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'were', 'will', 'with']);

// Function to clean text
function cleanText(text) {
    return text.toLowerCase()
        .replace(/[^\w\s]/g, '')
        .split(/\s+/)
        .filter(word => word.length > 2 && !stopWords.has(word));
}

// Function to compute TF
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

// Function to compute IDF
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

// Function to compute TF-IDF
function computeTFIDF(tf, idf) {
    const tfidf = {};
    for (let word in tf) {
        tfidf[word] = tf[word] * (idf[word] || 0);
    }
    return tfidf;
}

// Function to load documents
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

// Cosine Similarity
function cosineSimilarity(queryTFIDF, docTFIDF) {
    let dotProduct = 0, queryNorm = 0, docNorm = 0;
    for (let word in queryTFIDF) {
        dotProduct += queryTFIDF[word] * (docTFIDF[word] || 0);
        queryNorm += queryTFIDF[word] ** 2;
    }
    for (let word in docTFIDF) {
        docNorm += docTFIDF[word] ** 2;
    }
    queryNorm = Math.sqrt(queryNorm);
    docNorm = Math.sqrt(docNorm);
    if (queryNorm === 0 || docNorm === 0) return 0;
    return dotProduct / (queryNorm * docNorm);
}

// Search function
function search(query, documentsWords, documentsNames, idf) {
    const queryWords = cleanText(query);
    if (queryWords.length === 0) return [];
    
    const queryTF = computeTF(queryWords);
    const queryTFIDF = computeTFIDF(queryTF, idf);
    
    const results = [];
    for (let i = 0; i < documentsWords.length; i++) {
        const docTF = computeTF(documentsWords[i]);
        const docTFIDF = computeTFIDF(docTF, idf);
        const similarity = cosineSimilarity(queryTFIDF, docTFIDF);
        
        if (similarity > 0) {
            results.push({
                document: documentsNames[i],
                similarity: similarity
            });
        }
    }
    
    results.sort((a, b) => b.similarity - a.similarity);
    return results;
}

// Load documents once when server starts
console.log("🔍 Loading documents...");
const { documentsWords, documentsNames } = loadDocuments('./documents');
const idf = computeIDF(documentsWords);
console.log(`✅ Loaded ${documentsWords.length} documents`);

// API endpoint for search
app.post('/search', (req, res) => {
    const { query } = req.body;
    
    if (!query || query.trim() === '') {
        return res.json({ results: [] });
    }
    
    const results = search(query, documentsWords, documentsNames, idf);
    res.json({ results });
});

// Get list of all documents
app.get('/documents', (req, res) => {
    res.json({ documents: documentsNames });
});

app.listen(PORT, () => {
    console.log(`\n🚀 Server running at http://localhost:${PORT}`);
    console.log(`📄 Open this URL in your browser\n`);
});