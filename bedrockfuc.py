import json
import boto3
import uuid
import os

# Initialize clients outside the handler for warm starts
bedrock_client = boto3.client('bedrock-runtime')
s3_client = boto3.client('s3')

# Configuration from environment (keep secrets/config out of code)
MODEL_ID = os.environ.get('BEDROCK_MODEL_ID', 'amazon.nova-micro-v1:0')
MAX_TOKENS = int(os.environ.get('BEDROCK_MAX_TOKENS', '500'))
TEMPERATURE = float(os.environ.get('BEDROCK_TEMPERATURE', '0.7'))

def lambda_handler(event, context):
    try:
        # Parse the HTTP POST body
        body = json.loads(event.get('body', '{}'))
        user_prompt = body.get('prompt', 'Write a one-sentence greeting.')
        
        bucket_name = os.environ.get('S3_BUCKET_NAME')
        if not bucket_name:
            raise ValueError('S3_BUCKET_NAME environment variable is required')
        
        # 1. Call Amazon Bedrock using the Converse API
        response = bedrock_client.converse(
            modelId=MODEL_ID,
            messages=[{
                "role": "user",
                "content": [{"text": user_prompt}]
            }],
            inferenceConfig={
                "maxTokens": MAX_TOKENS,
                "temperature": TEMPERATURE
            }
        )
        
        # 2. Extract the model's text response
        generated_text = response['output']['message']['content'][0]['text']
        
        # 3. Save to S3 with a unique filename
        file_name = f"generation-{uuid.uuid4().hex[:8]}.txt"
        s3_client.put_object(
            Bucket=bucket_name,
            Key=file_name,
            Body=generated_text,
            ContentType='text/plain'
        )
        
        # 4. Return success to the API Gateway
        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': 'Success',
                'file_name': file_name,
                'content_preview': generated_text
            })
        }
        
    except Exception as e:
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }