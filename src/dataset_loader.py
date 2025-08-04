import re
import datetime
from typing import Dict, List, Tuple, Optional
import json

class DocumentVerifier:
    """Verify extracted document fields for banking documents"""
    
    def __init__(self):
        # Field validation patterns
        self.validation_patterns = {
            'account_number': r'^\d{8,12}$',
            'routing_number': r'^\d{9}$',
            'card_number': r'^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$',
            'ssn': r'^\d{3}-?\d{2}-?\d{4}$',
            'phone': r'^(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$',
            'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
            'zip_code': r'^\d{5}(-\d{4})?$',
            'amount': r'^\$?\d{1,3}(,\d{3})*(\.\d{2})?$',
            'date': r'^\d{1,2}[/-]\d{1,2}[/-]\d{4}$'
        }
        
        # Field requirements for different document types
        self.document_requirements = {
            'bank_statement': {
                'required': ['account_number', 'account_holder', 'statement_date', 'balance'],
                'optional': ['routing_number', 'address', 'phone']
            },
            'check': {
                'required': ['account_number', 'routing_number', 'check_number', 'amount', 'payee'],
                'optional': ['date', 'memo', 'signature']
            },
            'deposit_slip': {
                'required': ['account_number', 'amount', 'date'],
                'optional': ['routing_number', 'depositor_name']
            },
            'generic': {
                'required': ['account_number'],
                'optional': ['amount', 'date', 'name']
            }
        }
        
        # Confidence thresholds for different verification aspects
        self.confidence_thresholds = {
            'ocr_confidence': 70.0,
            'spell_correction': 0.6,
            'field_validation': 0.8,
            'overall_document': 0.7
        }
    
    def extract_fields(self, text: str) -> Dict:
        """Extract structured fields from OCR text"""
        fields = {}
        
        # Account number patterns
        account_patterns = [
            r'account\s*(?:number|#|no\.?)[\s:]*(\d{8,12})',
            r'acct\s*(?:number|#|no\.?)[\s:]*(\d{8,12})',
            r'account[\s:]*(\d{8,12})'
        ]
        
        for pattern in account_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                fields['account_number'] = match.group(1)
                break
        
        # Routing number
        routing_match = re.search(r'routing\s*(?:number|#)?[\s:]*(\d{9})', text, re.IGNORECASE)
        if routing_match:
            fields['routing_number'] = routing_match.group(1)
        
        # Check number
        check_match = re.search(r'check\s*(?:number|#|no\.?)[\s:]*(\d{3,6})', text, re.IGNORECASE)
        if check_match:
            fields['check_number'] = check_match.group(1)
        
        # Amount patterns
        amount_patterns = [
            r'amount[\s:]*\$?(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
            r'balance[\s:]*\$?(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
            r'\$(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)'
        ]
        
        for pattern in amount_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                fields['amount'] = match.group(1)
                break
        
        # Date patterns
        date_patterns = [
            r'date[\s:]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{4})'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                fields['date'] = match.group(1)
                break
        
        # Name patterns
        name_patterns = [
            r'(?:pay\s+to|payee)[\s:]*([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'name[\s:]*([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'account\s+holder[\s:]*([A-Z][a-z]+\s+[A-Z][a-z]+)'
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                fields['account_holder'] = match.group(1)
                break
        
        # Address pattern (simplified)
        address_match = re.search(r'(\d+\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln))', text, re.IGNORECASE)
        if address_match:
            fields['address'] = address_match.group(1)
        
        # Phone number
        phone_match = re.search(r'(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})', text)
        if phone_match:
            fields['phone'] = phone_match.group(1)
        
        # Email
        email_match = re.search(r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', text)
        if email_match:
            fields['email'] = email_match.group(1)
        
        return fields
    
    def validate_field(self, field_name: str, field_value: str) -> Tuple[bool, float, str]:
        """Validate a single field"""
        if not field_value or not field_value.strip():
            return False, 0.0, "Empty field"
        
        field_value = field_value.strip()
        
        # Special validation for specific fields
        if field_name == 'account_number':
            return self.validate_account_number(field_value)
        elif field_name == 'routing_number':
            return self.validate_routing_number(field_value)
        elif field_name == 'amount':
            return self.validate_amount(field_value)
        elif field_name == 'date':
            return self.validate_date(field_value)
        elif field_name == 'phone':
            return self.validate_phone(field_value)
        elif field_name == 'email':
            return self.validate_email(field_value)
        
        # Generic pattern validation
        if field_name in self.validation_patterns:
            pattern = self.validation_patterns[field_name]
            if re.match(pattern, field_value):
                return True, 1.0, "Valid format"
            else:
                return False, 0.0, f"Invalid format for {field_name}"
        
        # For fields without specific patterns, check basic validity
        if len(field_value) > 0:
            return True, 0.8, "Field present"
        
        return False, 0.0, "Invalid field"
    
    def validate_account_number(self, account_number: str) -> Tuple[bool, float, str]:
        """Validate account number with checksum if possible"""
        # Remove any non-digits
        digits_only = re.sub(r'\D', '', account_number)
        
        # Check length
        if len(digits_only) < 8 or len(digits_only) > 17:
            return False, 0.0, "Invalid account number length"
        
        # Basic format check
        if re.match(r'^\d{8,17}$', digits_only):
            # Could add more sophisticated validation (Luhn algorithm, etc.)
            return True, 0.9, "Valid account number format"
        
        return False, 0.0, "Invalid account number format"
    
    def validate_routing_number(self, routing_number: str) -> Tuple[bool, float, str]:
        """Validate routing number with checksum"""
        # Remove any non-digits
        digits_only = re.sub(r'\D', '', routing_number)
        
        if len(digits_only) != 9:
            return False, 0.0, "Routing number must be 9 digits"
        
        # Validate using the routing number checksum algorithm
        try:
            checksum = (
                3 * int(digits_only[0]) +
                7 * int(digits_only[1]) +
                int(digits_only[2]) +
                3 * int(digits_only[3]) +
                7 * int(digits_only[4]) +
                int(digits_only[5]) +
                3 * int(digits_only[6]) +
                7 * int(digits_only[7]) +
                int(digits_only[8])
            ) % 10
            
            if checksum == 0:
                return True, 1.0, "Valid routing number"
            else:
                return False, 0.3, "Invalid routing number checksum"
        except:
            return False, 0.0, "Error validating routing number"
    
    def validate_amount(self, amount: str) -> Tuple[bool, float, str]:
        """Validate monetary amount"""
        # Remove currency symbols and spaces
        cleaned = re.sub(r'[$\s]', '', amount)
        
        # Check format
        if re.match(r'^\d{1,10}(,\d{3})*(\.\d{2})?$', cleaned):
            try:
                # Convert to float to validate
                value = float(cleaned.replace(',', ''))
                if 0 <= value <= 999999999.99:
                    return True, 1.0, "Valid amount"
                else:
                    return False, 0.5, "Amount out of reasonable range"
            except:
                return False, 0.0, "Invalid amount format"
        
        return False, 0.0, "Invalid amount format"
    
    def validate_date(self, date_str: str) -> Tuple[bool, float, str]:
        """Validate date format and reasonableness"""
        date_formats = ['%m/%d/%Y', '%m-%d-%Y', '%d/%m/%Y', '%d-%m-%Y']
        
        for fmt in date_formats:
            try:
                parsed_date = datetime.datetime.strptime(date_str, fmt)
                
                # Check if date is reasonable (not too far in past/future)
                current_year = datetime.datetime.now().year
                if abs(parsed_date.year - current_year) <= 10:
                    return True, 1.0, "Valid date"
                else:
                    return False, 0.7, "Date seems unreasonable"
            except:
                continue
        
        return False, 0.0, "Invalid date format"
    
    def validate_phone(self, phone: str) -> Tuple[bool, float, str]:
        """Validate phone number"""
        # Remove all non-digits
        digits_only = re.sub(r'\D', '', phone)
        
        if len(digits_only) == 10:
            return True, 1.0, "Valid phone number"
        elif len(digits_only) == 11 and digits_only[0] == '1':
            return True, 1.0, "Valid phone number with country code"
        else:
            return False, 0.0, "Invalid phone number"
    
    def validate_email(self, email: str) -> Tuple[bool, float, str]:
        """Validate email address"""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if re.match(pattern, email):
            return True, 1.0, "Valid email"
        return False, 0.0, "Invalid email format"
    
    def verify_document(self, extracted_fields: Dict, document_type: str = 'generic') -> Dict:
        """Comprehensive document verification"""
        verification_result = {
            'document_type': document_type,
            'fields': {},
            'overall_confidence': 0.0,
            'is_valid': False,
            'missing_required_fields': [],
            'validation_errors': [],
            'warnings': []
        }
        
        # Get requirements for document type
        requirements = self.document_requirements.get(document_type, self.document_requirements['generic'])
        required_fields = requirements['required']
        
        # Validate each extracted field
        field_confidences = []
        
        for field_name, field_value in extracted_fields.items():
            is_valid, confidence, message = self.validate_field(field_name, field_value)
            
            verification_result['fields'][field_name] = {
                'value': field_value,
                'is_valid': is_valid,
                'confidence': confidence,
                'message': message
            }
            
            field_confidences.append(confidence)
            
            if not is_valid and field_name in required_fields:
                verification_result['validation_errors'].append(f"{field_name}: {message}")
        
        # Check for missing required fields
        for required_field in required_fields:
            if required_field not in extracted_fields:
                verification_result['missing_required_fields'].append(required_field)
        
        # Calculate overall confidence
        if field_confidences:
            verification_result['overall_confidence'] = sum(field_confidences) / len(field_confidences)
        
        # Determine if document is valid
        has_required_fields = len(verification_result['missing_required_fields']) == 0
        has_no_critical_errors = len(verification_result['validation_errors']) == 0
        meets_confidence_threshold = verification_result['overall_confidence'] >= self.confidence_thresholds['overall_document']
        
        verification_result['is_valid'] = has_required_fields and has_no_critical_errors and meets_confidence_threshold
        
        # Add warnings for low confidence fields
        for field_name, field_info in verification_result['fields'].items():
            if field_info['confidence'] < 0.7:
                verification_result['warnings'].append(f"Low confidence for {field_name}: {field_info['confidence']:.2f}")
        
        return verification_result
    
    def generate_verification_report(self, verification_result: Dict) -> str:
        """Generate a human-readable verification report"""
        report_lines = []
        report_lines.append(f"Document Verification Report")
        report_lines.append("=" * 40)
        report_lines.append(f"Document Type: {verification_result['document_type']}")
        report_lines.append(f"Overall Valid: {'✓' if verification_result['is_valid'] else '✗'}")
        report_lines.append(f"Overall Confidence: {verification_result['overall_confidence']:.2f}")
        report_lines.append("")
        
        # Field details
        report_lines.append("Field Validation Results:")
        report_lines.append("-" * 30)
        for field_name, field_info in verification_result['fields'].items():
            status = "✓" if field_info['is_valid'] else "✗"
            report_lines.append(f"{status} {field_name}: {field_info['value']}")
            report_lines.append(f"   Confidence: {field_info['confidence']:.2f}")
            report_lines.append(f"   Message: {field_info['message']}")
            report_lines.append("")
        
        # Missing fields
        if verification_result['missing_required_fields']:
            report_lines.append("Missing Required Fields:")
            for field in verification_result['missing_required_fields']:
                report_lines.append(f"  - {field}")
            report_lines.append("")
        
        # Validation errors
        if verification_result['validation_errors']:
            report_lines.append("Validation Errors:")
            for error in verification_result['validation_errors']:
                report_lines.append(f"  - {error}")
            report_lines.append("")
        
        # Warnings
        if verification_result['warnings']:
            report_lines.append("Warnings:")
            for warning in verification_result['warnings']:
                report_lines.append(f"  - {warning}")
        
        return "\n".join(report_lines)

def test_document_verifier():
    """Test the document verification functionality"""
    verifier = DocumentVerifier()
    
    # Test case 1: Valid bank statement
    test_fields_1 = {
        'account_number': '1234567890',
        'account_holder': 'John Doe',
        'routing_number': '021000021',
        'amount': '$1,250.00',
        'date': '12/15/2024',
        'address': '123 Main Street'
    }
    
    print("Test Case 1: Valid Bank Statement")
    print("-" * 40)
    result1 = verifier.verify_document(test_fields_1, 'bank_statement')
    print(verifier.generate_verification_report(result1))
    print("\n" + "="*60 + "\n")
    
    # Test case 2: Invalid check with errors
    test_fields_2 = {
        'account_number': '123',  # Too short
        'routing_number': '123456789',  # Invalid checksum
        'check_number': 'ABC',  # Non-numeric
        'amount': '$-50.00',  # Invalid format
        'payee': 'Jane Smith'
    }
    
    print("Test Case 2: Invalid Check")
    print("-" * 40)
    result2 = verifier.verify_document(test_fields_2, 'check')
    print(verifier.generate_verification_report(result2))

if __name__ == "__main__":
    test_document_verifier()