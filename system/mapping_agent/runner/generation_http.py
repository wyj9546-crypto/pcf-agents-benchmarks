"""Use the question window for the provider's generation response."""
import httpx
from checkpoints import billing_error


class GenerationReadTimeout(httpx.AsyncBaseTransport):
    def __init__(self, seconds, *, transport=None):
        self.seconds = seconds
        self.transport = transport
        self.payment_status = None

    async def handle_async_request(self, request):
        if request.method == 'POST' and request.url.path.endswith('/chat/completions'):
            request.extensions['timeout'] = {
                **request.extensions['timeout'], 'read': self.seconds,
            }
        # The native clients use buffered replies. Let the ordinary HTTPX client
        # perform the request with its system proxy and certificate settings.
        async with httpx.AsyncClient(transport=self.transport) as client:
            response = await client.send(request)
            problem = None
            if response.is_error:
                problem = {'http_status': response.status_code, 'message': response.text}
            elif request.method == 'POST' and request.url.path.endswith('/chat/completions'):
                try:
                    body = response.json()
                except ValueError:
                    body = None
                if isinstance(body, dict) and body.get('error'):
                    problem = body['error']
            if billing_error(problem):
                self.payment_status = response.status_code
            return response
