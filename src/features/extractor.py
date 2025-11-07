# Feature Extraction Module
"""
Advanced feature extraction for resume-job description matching.
Extracts skills, experience, education, and semantic features.
"""

import re
import nltk
from typing import Dict, List, Tuple
import numpy as np
from collections import Counter
from sentence_transformers import SentenceTransformer
# Load spaCy model (optional)
try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        nlp = None
        print("Warning: spaCy model not found. Install with: python -m spacy download en_core_web_sm")
except ImportError:
    nlp = None
    print("Warning: spaCy not installed. Some features may be unavailable.")

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model: python -m spacy download en_core_web_sm")
    nlp = None


class FeatureExtractor:
    """Extract structured features from resume and job description text."""
    
    def __init__(self):
        """Initialize feature extractor with models."""
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.skills_keywords = self._load_skills_keywords()
    
    def _load_skills_keywords(self) -> List[str]:
        """Load comprehensive skills keywords."""
        return [
            # Programming Languages
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust', 'ruby', 'php',
            'swift', 'kotlin', 'scala', 'r', 'matlab', 'perl', 'shell', 'bash',
            # Frameworks & Libraries
            'react', 'angular', 'vue', 'django', 'flask', 'fastapi', 'spring', 'express',
            'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy',
            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform', 'ansible', 'jenkins',
            'ci/cd', 'github actions', 'gitlab', 'circleci',
            # Databases
            'postgresql', 'mysql', 'mongodb', 'redis', 'elasticsearch', 'cassandra',
            'sql', 'nosql', 'dynamodb', 's3',
            # Tools & Others
            'git', 'linux', 'agile', 'scrum', 'microservices', 'rest api', 'graphql',
            'machine learning', 'deep learning', 'nlp', 'computer vision', 'data science'
        ]
    
    def extract_skills(self, text: str) -> List[str]:
        """Extract technical skills from text."""
        text_lower = text.lower()
        found_skills = []
        
        for skill in self.skills_keywords:
            if skill in text_lower:
                found_skills.append(skill)
        
        return list(set(found_skills))
    
    def extract_experience_years(self, text: str) -> float:
        """Extract years of experience from text."""
        patterns = [
            r'(\d+\.?\d*)\+?\s*years?\s*(?:of\s*)?experience',
            r'experience\s*(?:of\s*)?(\d+\.?\d*)\+?\s*years?',
            r'(\d+\.?\d*)\+?\s*y\.?o\.?e\.?',
            r'(\d+\.?\d*)\+?\s*yrs?\s*(?:exp|experience)',
            r'(\d+\.?\d*)\+?\s*years?\s*(?:in|working)',
            r'(\d+\.?\d*)\+?\s*years?\s*(?:building|developing|engineering)',
            # Pattern for "X+ years" without "experience" keyword
            r'(\d+\.?\d*)\+?\s*years?',
        ]
        
        text_lower = text.lower()
        max_years = 0.0
        
        for pattern in patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                years = float(match.group(1))
                max_years = max(max_years, years)
        
        # Also check for date ranges in experience section
        # Only use date ranges if no explicit "X years" pattern was found
        if max_years == 0:
            # Extract only the EXPERIENCE section to avoid matching education dates
            # Look for "EXPERIENCE" as a section header (typically on its own line)
            experience_section = ""
            
            # First, find the EXPERIENCE section start
            exp_start = text_lower.find('\nexperience\n')
            if exp_start == -1:
                exp_start = text_lower.find('\nexperience ')
            if exp_start == -1:
                exp_start = text_lower.find('experience\n')
            
            if exp_start != -1:
                # Find where EXPERIENCE section ends (next major section)
                exp_start_idx = exp_start + len('experience')
                if text_lower[exp_start_idx:exp_start_idx+1] == '\n':
                    exp_start_idx += 1
                elif text_lower[exp_start_idx:exp_start_idx+1] == ' ':
                    exp_start_idx = text_lower.find('\n', exp_start_idx) + 1
                
                # Find next section
                next_sections = ['\nprojects', '\nachievements', '\neducation', '\nskills', '\nsummary']
                next_idx = len(text_lower)
                for section in next_sections:
                    idx = text_lower.find(section, exp_start)
                    if idx != -1 and idx < next_idx:
                        next_idx = idx
                
                experience_section = text_lower[exp_start_idx:next_idx].strip()
            
            if not experience_section or len(experience_section) < 50:
                # Fallback: try regex patterns
                patterns = [
                    r'\n\s*experience\s*\n(.*?)(?=\n\s*(?:projects|achievements|education|skills|summary|$))',
                    r'\n\s*experience\s*[:\-]?\s*\n(.*?)(?=\n\s*(?:projects|achievements|education|skills|summary|$))',
                    r'^experience\s*\n(.*?)(?=\n\s*(?:projects|achievements|education|skills|summary|$))',
                ]
                
                for pattern in patterns:
                    exp_match = re.search(pattern, text_lower, re.DOTALL | re.IGNORECASE | re.MULTILINE)
                    if exp_match:
                        experience_section = exp_match.group(1).strip()
                        date_check = re.search(r'\d{4}', experience_section)
                        if date_check and len(experience_section) > 50:
                            break
            
            if not experience_section or len(experience_section) < 50:
                # Final fallback: use entire text
                experience_section = text_lower
            
            # Look for date patterns like "Apr 2022 - Mar 2024" in experience section only
            date_pattern = r'(\w+\s+\d{4})\s*[-–]\s*(\w+\s+\d{4}|present|current)'
            matches = list(re.finditer(date_pattern, experience_section))
            
            if matches:
                # Calculate total months from all date ranges (non-overlapping)
                from datetime import datetime
                current_year = datetime.now().year
                current_month = datetime.now().month
                
                # Collect all date ranges
                date_ranges = []
                for match in matches:
                    start_date_str = match.group(1)
                    end_date_str = match.group(2)
                    
                    try:
                        # Extract year from start date
                        start_year_match = re.search(r'(\d{4})', start_date_str)
                        if not start_year_match:
                            continue
                        
                        start_year = int(start_year_match.group(1))
                        
                        # Skip future start dates (including current year if it's a future month)
                        # Extract month from start date if possible
                        month_names = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                                     'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
                        start_month = 6  # Default to middle of year
                        for i, month in enumerate(month_names, 1):
                            if month in start_date_str.lower():
                                start_month = i
                                break
                        
                        # Skip if start date is in the future
                        if start_year > current_year or (start_year == current_year and start_month > current_month):
                            continue
                        
                        # Determine end year
                        if 'present' in end_date_str or 'current' in end_date_str:
                            end_year = current_year
                            end_month = current_month
                        else:
                            end_year_match = re.search(r'(\d{4})', end_date_str)
                            if not end_year_match:
                                continue
                            end_year = int(end_year_match.group(1))
                            # Extract month from end date if possible
                            end_month = 6  # Default to middle of year
                            for i, month in enumerate(month_names, 1):
                                if month in end_date_str.lower():
                                    end_month = i
                                    break
                        
                        # Skip if end date is before start date
                        if end_year < start_year or (end_year == start_year and end_month < start_month):
                            continue
                        
                        # Calculate months difference using actual months
                        months_diff = (end_year - start_year) * 12 + (end_month - start_month)
                        
                        # Only count positive ranges
                        if months_diff > 0:
                            date_ranges.append((start_year * 12 + start_month, end_year * 12 + end_month))
                    except Exception:
                        # Skip invalid date ranges
                        continue
                
                if date_ranges:
                    # Sort by start date
                    date_ranges.sort(key=lambda x: x[0])
                    
                    # Calculate total months (handling overlaps)
                    total_months = 0
                    merged_ranges = []
                    
                    for start, end in date_ranges:
                        if not merged_ranges:
                            merged_ranges.append((start, end))
                        else:
                            last_start, last_end = merged_ranges[-1]
                            # If overlapping or adjacent, merge
                            if start <= last_end:
                                merged_ranges[-1] = (last_start, max(last_end, end))
                            else:
                                merged_ranges.append((start, end))
                    
                    # Sum up non-overlapping ranges
                    for start, end in merged_ranges:
                        total_months += (end - start)
                    
                    if total_months > 0:
                        max_years = total_months / 12.0
        
        return max_years
    
    def extract_education_level(self, text: str) -> int:
        """Extract education level (PhD=4, Master=3, Bachelor=2, Associate=1, None=0)."""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['phd', 'ph.d', 'doctorate', 'doctoral']):
            return 4
        elif any(word in text_lower for word in ['master', 'ms', 'm.s', 'mba', 'm.sc']):
            return 3
        elif any(word in text_lower for word in ['bachelor', 'bs', 'b.s', 'b.sc', 'ba', 'b.a']):
            return 2
        elif any(word in text_lower for word in ['associate', 'diploma']):
            return 1
        else:
            return 0
    
    def extract_certifications(self, text: str) -> List[str]:
        """Extract certifications mentioned."""
        cert_keywords = [
            'aws certified', 'azure certified', 'gcp certified', 'pmp', 'scrum master',
            'cisco', 'oracle', 'salesforce', 'microsoft certified', 'google cloud'
        ]
        
        found_certs = []
        text_lower = text.lower()
        
        for cert in cert_keywords:
            if cert in text_lower:
                found_certs.append(cert)
        
        return found_certs
    
    def calculate_skill_overlap(self, resume_skills: List[str], jd_skills: List[str]) -> float:
        """Calculate skill overlap ratio."""
        if not jd_skills:
            return 0.0
        
        overlap = len(set(resume_skills) & set(jd_skills))
        return overlap / len(jd_skills) if jd_skills else 0.0
    
    def semantic_similarity(self, resume_text: str, jd_text: str) -> float:
        """Calculate semantic similarity using sentence transformers."""
        embeddings = self.semantic_model.encode([resume_text, jd_text])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(similarity)
    
    def extract_all_features(self, resume_text: str, jd_text: str) -> Dict[str, float]:
        """Extract all features for a resume-JD pair."""
        resume_skills = self.extract_skills(resume_text)
        jd_skills = self.extract_skills(jd_text)
        
        features = {
            'resume_skills_count': len(resume_skills),
            'jd_skills_count': len(jd_skills),
            'skill_overlap_ratio': self.calculate_skill_overlap(resume_skills, jd_skills),
            'experience_years': self.extract_experience_years(resume_text),
            'education_level': self.extract_education_level(resume_text),
            'certifications_count': len(self.extract_certifications(resume_text)),
            'semantic_similarity': self.semantic_similarity(resume_text, jd_text),
            'resume_length': len(resume_text.split()),
            'jd_length': len(jd_text.split()),
            'length_ratio': len(resume_text.split()) / len(jd_text.split()) if jd_text else 0.0
        }
        
        return features

