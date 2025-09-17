import os
import json
import sqlite3
import hashlib
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from groq import Groq
from ddgs import DDGS
from dotenv import load_dotenv
import requests
from sentence_transformers import SentenceTransformer

load_dotenv()

class MemoryStore:
    """Handles both short-term and long-term memory storage"""
    
    def __init__(self, user_id: str = "default_user"):
        self.user_id = user_id
        self.db_path = f"memory_{user_id}.db"
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Short-term memory (session-based)
        self.short_term_memory = []
        self.max_short_term_messages = 10
        
        # Initialize database for long-term memory
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database for persistent memory"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                user_message TEXT,
                assistant_response TEXT,
                tools_used TEXT,
                session_id TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT,
                memory_type TEXT,
                importance INTEGER,
                timestamp TEXT,
                tags TEXT,
                embedding BLOB
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_profile (
                key TEXT PRIMARY KEY,
                value TEXT,
                timestamp TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_to_short_term(self, message: Dict[str, Any]):
        """Add message to short-term memory buffer"""
        self.short_term_memory.append({
            **message,
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep only recent messages
        if len(self.short_term_memory) > self.max_short_term_messages:
            self.short_term_memory.pop(0)
    
    def get_short_term_context(self) -> List[Dict[str, Any]]:
        """Get recent conversation context"""
        return self.short_term_memory.copy()
    
    def save_conversation(self, user_msg: str, assistant_response: str, 
                         tools_used: List[str], session_id: str):
        """Save complete conversation turn to long-term storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO conversations (timestamp, user_message, assistant_response, tools_used, session_id)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            user_msg,
            assistant_response,
            json.dumps(tools_used),
            session_id
        ))
        
        conn.commit()
        conn.close()
    
    def extract_and_store_memories(self, conversation_data: Dict[str, Any]):
        """Extract important information and store as long-term memories"""
        try:
            # Simple extraction rules (you can make this more sophisticated)
            user_msg = conversation_data.get('user_message', '')
            assistant_response = conversation_data.get('assistant_response', '')
            tools_used = conversation_data.get('tools_used', [])
            
            # Extract potential memories
            memories_to_store = []
            
            # Check for user preferences or personal info
            preference_keywords = ['i like', 'i prefer', 'i am', 'my name is', 'i work', 'i live']
            for keyword in preference_keywords:
                if keyword in user_msg.lower():
                    memories_to_store.append({
                        'content': user_msg,
                        'type': 'user_preference',
                        'importance': 8
                    })
                    break
            
            # Store weather queries with location for future reference
            if 'get_weather' in tools_used and 'weather' in user_msg.lower():
                memories_to_store.append({
                    'content': f"User asked about weather: {user_msg}",
                    'type': 'location_interest',
                    'importance': 6
                })
            
            # Store news topics of interest
            if 'search_news' in tools_used:
                memories_to_store.append({
                    'content': f"User interested in news about: {user_msg}",
                    'type': 'topic_interest',
                    'importance': 5
                })
            
            # Store important facts from responses
            if any(word in assistant_response.lower() for word in ['important', 'remember', 'note that']):
                memories_to_store.append({
                    'content': assistant_response[:200] + "...",
                    'type': 'important_fact',
                    'importance': 7
                })
            
            # Save to database
            for memory in memories_to_store:
                self._store_memory(memory)
        
        except Exception as e:
            print(f"Memory extraction error: {e}")
    
    def _store_memory(self, memory_data: Dict[str, Any]):
        """Store individual memory with embedding"""
        try:
            content = memory_data['content']
            embedding = self.embedding_model.encode(content)
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO memories (content, memory_type, importance, timestamp, embedding)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                content,
                memory_data['type'],
                memory_data['importance'],
                datetime.now().isoformat(),
                embedding.tobytes()
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            print(f"Error storing memory: {e}")
    
    def retrieve_relevant_memories(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Retrieve memories relevant to current query"""
        try:
            query_embedding = self.embedding_model.encode(query)
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT content, memory_type, importance, timestamp, embedding 
                FROM memories 
                ORDER BY importance DESC
            ''')
            
            memories = cursor.fetchall()
            conn.close()
            
            if not memories:
                return []
            
            # Calculate similarity scores
            relevant_memories = []
            for memory in memories:
                stored_embedding = np.frombuffer(memory[4], dtype=np.float32)
                similarity = np.dot(query_embedding, stored_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(stored_embedding)
                )
                
                if similarity > 0.3:  # Similarity threshold
                    relevant_memories.append({
                        'content': memory[0],
                        'type': memory[1],
                        'importance': memory[2],
                        'timestamp': memory[3],
                        'similarity': similarity
                    })
            
            # Sort by similarity and return top results
            relevant_memories.sort(key=lambda x: x['similarity'], reverse=True)
            return relevant_memories[:limit]
            
        except Exception as e:
            print(f"Memory retrieval error: {e}")
            return []
    
    def get_recent_conversations(self, days: int = 7, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recent conversations for context"""
        try:
            cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT user_message, assistant_response, tools_used, timestamp
                FROM conversations 
                WHERE timestamp > ?
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (cutoff_date, limit))
            
            conversations = cursor.fetchall()
            conn.close()
            
            return [
                {
                    'user_message': conv[0],
                    'assistant_response': conv[1],
                    'tools_used': json.loads(conv[2]) if conv[2] else [],
                    'timestamp': conv[3]
                }
                for conv in conversations
            ]
            
        except Exception as e:
            print(f"Error retrieving recent conversations: {e}")
            return []

class WebSearchTool:
    """Tool for searching the web and getting latest news"""
    
    def __init__(self):
        self.ddgs = DDGS()
    
    def search_news(self, query: str) -> Dict[str, Any]:
        try:
            news_query = f"{query} news latest"
            results = list(self.ddgs.text(news_query, max_results=5))
            
            formatted_results = "\n".join([
                f"Title: {r.get('title', 'N/A')}\nURL: {r.get('href', 'N/A')}\nSnippet: {r.get('body', 'N/A')}\n"
                for r in results
            ])
            
            return {
                "success": True,
                "results": formatted_results,
                "query": news_query
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "query": query
            }

class WeatherTool:
    """Tool for getting current weather information"""
    
    def __init__(self):
        self.api_key = os.getenv("OPENWEATHER_API_KEY")
        self.base_url = "http://api.openweathermap.org/data/2.5/weather"
    
    def get_weather(self, city: str) -> Dict[str, Any]:
        try:
            if not self.api_key:
                return {
                    "success": False,
                    "error": "OpenWeather API key not found"
                }
            
            params = {
                "q": city,
                "appid": self.api_key,
                "units": "metric"
            }
            
            response = requests.get(self.base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            weather_info = {
                "city": data["name"],
                "country": data["sys"]["country"],
                "temperature": data["main"]["temp"],
                "description": data["weather"][0]["description"],
                "humidity": data["main"]["humidity"],
                "wind_speed": data["wind"]["speed"]
            }
            
            return {
                "success": True,
                "weather": weather_info
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

class MultiToolAIAgentWithMemory:
    """Enhanced AI Agent with memory capabilities"""
    
    def __init__(self, user_id: str = "default_user"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.web_search = WebSearchTool()
        self.weather_tool = WeatherTool()
        self.memory = MemoryStore(user_id)
        self.session_id = hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]
        
        print(f"🧠 Memory-enabled AI Agent initialized for user: {user_id}")
        
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_news",
                    "description": "Search for current news, recent events, or breaking news ONLY when user explicitly asks for news, current events, latest information, or recent developments about a specific topic.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Specific news topic to search for"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather information ONLY when user specifically asks about weather, temperature, climate, or weather conditions for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "Name of the city for weather information"
                            }
                        },
                        "required": ["city"]
                    }
                }
            }
        ]
    
    def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool based on name and arguments"""
        print(f"🔧 Using tool: {tool_name}")
        
        if tool_name == "search_news":
            return self.web_search.search_news(arguments.get("query", ""))
        elif tool_name == "get_weather":
            return self.weather_tool.get_weather(arguments.get("city", ""))
        else:
            return {"success": False, "error": f"Unknown tool: {tool_name}"}
    
    def _is_simple_conversation(self, message: str) -> bool:
        """Check if message is a simple greeting or conversation"""
        simple_patterns = [
            "hello", "hi", "hey", "good morning", "good afternoon", 
            "good evening", "how are you", "what's up", "thank you",
            "thanks", "bye", "goodbye", "nice to meet you"
        ]
        return any(pattern in message.lower() for pattern in simple_patterns)
    
    def _build_context_with_memory(self, user_message: str) -> List[Dict[str, Any]]:
        """Build conversation context including relevant memories"""
        messages = []
        
        # 1. Retrieve relevant long-term memories
        relevant_memories = self.memory.retrieve_relevant_memories(user_message)
        
        # 2. Get recent conversation context
        recent_context = self.memory.get_short_term_context()
        
        # 3. Build system prompt with memory context
        memory_context = ""
        if relevant_memories:
            memory_context += "\n\nRelevant memories from previous conversations:\n"
            for memory in relevant_memories:
                memory_context += f"- {memory['content'][:100]}...\n"
        
        system_prompt = f"""You are a helpful AI assistant with memory capabilities. You can remember previous conversations and user preferences.

        Only use the available tools when the user specifically requests current news/information or weather data. For greetings, general conversation, questions about yourself, or topics you can answer directly, respond normally without using any tools.
        
        {memory_context}
        
        Use this context to provide more personalized and contextual responses, but don't explicitly mention that you're using memory unless relevant."""
        
        messages.append({
            "role": "system",
            "content": system_prompt
        })
        
        # 4. Add recent conversation history
        for msg in recent_context[-5:]:  # Last 5 messages for context
            if msg.get("role") in ["user", "assistant"]:
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        # 5. Add current user message
        messages.append({
            "role": "user",
            "content": user_message
        })
        
        return messages
    
    def chat(self, user_message: str) -> str:
        """Enhanced chat function with memory integration"""
        try:
            print(f"🧠 Processing with memory context...")
            
            # Add user message to short-term memory
            self.memory.add_to_short_term({
                "role": "user",
                "content": user_message
            })
            
            # Build context with memory
            messages = self._build_context_with_memory(user_message)
            
            tools_used = []
            
            # Skip tools for simple conversation
            if self._is_simple_conversation(user_message):
                print("💬 Simple conversation - no tools needed")
                response = self.client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=messages,
                    max_tokens=1000,
                    temperature=0.1
                )
                assistant_response = response.choices[0].message.content
            else:
                # Use tools for complex queries
                response = self.client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                    max_tokens=1000,
                    temperature=0.1
                )
                
                message = response.choices[0].message
                
                if message.tool_calls:
                    print(f"🚀 AI requested {len(message.tool_calls)} tool call(s)")
                    
                    # Process tool calls
                    tool_results = []
                    for tool_call in message.tool_calls:
                        function_name = tool_call.function.name
                        function_args = json.loads(tool_call.function.arguments)
                        tools_used.append(function_name)
                        
                        result = self._call_tool(function_name, function_args)
                        
                        tool_results.append({
                            "tool_call_id": tool_call.id,
                            "role": "tool",
                            "name": function_name,
                            "content": json.dumps(result)
                        })
                    
                    # Create conversation with tool results
                    messages.extend([
                        {
                            "role": "assistant",
                            "content": message.content,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments
                                    }
                                } for tc in message.tool_calls
                            ]
                        }
                    ])
                    messages.extend(tool_results)
                    
                    # Get final response
                    final_response = self.client.chat.completions.create(
                        model="llama-3.1-8b-instant",
                        messages=messages,
                        tools=self.tools,
                        max_tokens=1000,
                        temperature=0.1
                    )
                    
                    assistant_response = final_response.choices[0].message.content
                else:
                    print("💬 No tools used - direct response")
                    assistant_response = message.content
            
            # Add assistant response to short-term memory
            self.memory.add_to_short_term({
                "role": "assistant",
                "content": assistant_response
            })
            
            # Save conversation and extract memories
            self.memory.save_conversation(
                user_message, 
                assistant_response, 
                tools_used, 
                self.session_id
            )
            
            # Extract and store important memories
            self.memory.extract_and_store_memories({
                "user_message": user_message,
                "assistant_response": assistant_response,
                "tools_used": tools_used
            })
            
            return assistant_response
            
        except Exception as e:
            error_message = f"Sorry, I encountered an error: {str(e)}"
            
            self.memory.add_to_short_term({
                "role": "assistant",
                "content": error_message
            })
            
            return error_message
    
    def show_memory_stats(self):
        """Display memory statistics"""
        print("\n🧠 Memory Statistics:")
        print(f"Short-term memory: {len(self.memory.short_term_memory)} messages")
        
        try:
            conn = sqlite3.connect(self.memory.db_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT COUNT(*) FROM conversations")
            conv_count = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM memories")
            memory_count = cursor.fetchone()[0]
            
            print(f"Total conversations: {conv_count}")
            print(f"Stored memories: {memory_count}")
            
            conn.close()
        except Exception as e:
            print(f"Error reading stats: {e}")
    
    def clear_memory(self, memory_type: str = "all"):
        """Clear memory (use with caution)"""
        if memory_type in ["short", "all"]:
            self.memory.short_term_memory = []
            print("Short-term memory cleared")
        
        if memory_type in ["long", "all"]:
            try:
                conn = sqlite3.connect(self.memory.db_path)
                cursor = conn.cursor()
                cursor.execute("DELETE FROM conversations")
                cursor.execute("DELETE FROM memories")
                conn.commit()
                conn.close()
                print("Long-term memory cleared")
            except Exception as e:
                print(f"Error clearing long-term memory: {e}")

def main():
    """Interactive main function with memory-enabled agent"""
    print("🤖 Memory-Enabled Multi-Tool AI Agent")
    print("=" * 50)
    print("Features:")
    print("📰 Web search for latest news")
    print("🌤️  Current weather information")
    print("🧠 Remembers conversations and preferences")
    print("\nCommands:")
    print("- 'memory' - Show memory statistics")
    print("- 'clear memory' - Clear all memory")
    print("- 'quit' - Exit")
    print()
    
    # You can specify a user_id for personalized memory
    user_id = input("Enter your name (or press Enter for default): ").strip() or "default_user"
    agent = MultiToolAIAgentWithMemory(user_id)
    
    while True:
        try:
            user_input = input(f"\n{user_id}: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("Goodbye! Your memories have been saved. 👋")
                break
            
            elif user_input.lower() == 'memory':
                agent.show_memory_stats()
                continue
            
            elif user_input.lower() == 'clear memory':
                confirm = input("Are you sure? (yes/no): ")
                if confirm.lower() == 'yes':
                    agent.clear_memory()
                continue
            
            elif not user_input:
                print("Please enter a message.")
                continue
            
            print(f"\n🤖 Agent: ", end="")
            response = agent.chat(user_input)
            print(response)
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\nGoodbye! Your memories have been saved. 👋")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    # Add numpy import for similarity calculations
    import numpy as np
    main()
