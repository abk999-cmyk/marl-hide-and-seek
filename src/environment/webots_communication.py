"""Webots communication protocol for hide and seek environment.

Implements socket-based communication between Python RL environment
and Webots supervisor controller.
"""

import socket
import json
import struct
import logging
import time
from typing import Dict, Any, Optional, List
import numpy as np


class WebotsConnection:
    """Manages socket connection to Webots supervisor."""
    
    def __init__(self, host: str = 'localhost', port: int = 10020, timeout: float = 30.0):
        """Initialize Webots connection.
        
        Args:
            host: Hostname for socket connection
            port: Port for socket connection
            timeout: Connection timeout in seconds
        """
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket: Optional[socket.socket] = None
        self.connected = False
        
        logging.info(f"Webots connection initialized: {host}:{port}")
    
    def connect(self) -> bool:
        """Establish connection to Webots supervisor.
        
        Returns:
            True if connection successful
        """
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            
            logging.info(f"Attempting to connect to Webots at {self.host}:{self.port}...")
            self.socket.connect((self.host, self.port))
            
            self.connected = True
            logging.info("Successfully connected to Webots supervisor")
            return True
            
        except (socket.timeout, ConnectionRefusedError) as e:
            logging.warning(f"Failed to connect to Webots: {e}")
            logging.warning("Webots may not be running or supervisor not initialized")
            self.connected = False
            return False
    
    def disconnect(self):
        """Close connection to Webots."""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
            self.socket = None
        self.connected = False
        logging.info("Disconnected from Webots")
    
    def send_message(self, message: Dict[str, Any]) -> bool:
        """Send JSON message to Webots.
        
        Args:
            message: Dictionary to send
            
        Returns:
            True if sent successfully
        """
        if not self.connected or not self.socket:
            logging.error("Not connected to Webots")
            return False
        
        try:
            # Serialize to JSON
            json_data = json.dumps(message)
            json_bytes = json_data.encode('utf-8')
            
            # Send length prefix (4 bytes) + data
            length = len(json_bytes)
            self.socket.sendall(struct.pack('!I', length))
            self.socket.sendall(json_bytes)
            
            return True
            
        except (socket.error, BrokenPipeError) as e:
            logging.error(f"Failed to send message: {e}")
            self.connected = False
            return False
    
    def receive_message(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Receive JSON message from Webots.
        
        Args:
            timeout: Optional timeout for this receive (overrides default)
            
        Returns:
            Dictionary message or None if failed
        """
        if not self.connected or not self.socket:
            logging.error("Not connected to Webots")
            return None
        
        try:
            # Set timeout if specified
            if timeout is not None:
                self.socket.settimeout(timeout)
            
            # Receive length prefix (4 bytes)
            length_bytes = self._recv_exactly(4)
            if not length_bytes:
                return None
            
            length = struct.unpack('!I', length_bytes)[0]
            
            # Receive data
            json_bytes = self._recv_exactly(length)
            if not json_bytes:
                return None
            
            # Deserialize JSON
            json_data = json_bytes.decode('utf-8')
            message = json.loads(json_data)
            
            # Restore original timeout
            if timeout is not None:
                self.socket.settimeout(self.timeout)
            
            return message
            
        except (socket.timeout, socket.error, json.JSONDecodeError) as e:
            logging.error(f"Failed to receive message: {e}")
            return None
    
    def _recv_exactly(self, n: int) -> Optional[bytes]:
        """Receive exactly n bytes from socket.
        
        Args:
            n: Number of bytes to receive
            
        Returns:
            Bytes received or None if failed
        """
        data = b''
        while len(data) < n:
            try:
                chunk = self.socket.recv(n - len(data))
                if not chunk:
                    return None
                data += chunk
            except socket.error:
                return None
        return data
    
    def request_response(self, 
                        request: Dict[str, Any],
                        timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Send request and wait for response.
        
        Args:
            request: Request message
            timeout: Optional timeout for response
            
        Returns:
            Response message or None if failed
        """
        if not self.send_message(request):
            return None
        
        return self.receive_message(timeout=timeout)


class WebotsEnvironmentBridge:
    """Bridge between Gymnasium environment and Webots supervisor."""
    
    def __init__(self, host: str = 'localhost', port: int = 10020):
        """Initialize bridge.
        
        Args:
            host: Webots supervisor host
            port: Webots supervisor port
        """
        self.connection = WebotsConnection(host, port)
        self.connected = False
        
    def connect(self) -> bool:
        """Connect to Webots supervisor.
        
        Returns:
            True if connection successful
        """
        self.connected = self.connection.connect()
        return self.connected
    
    def disconnect(self):
        """Disconnect from Webots supervisor."""
        self.connection.disconnect()
        self.connected = False
    
    def reset_simulation(self, team_size: int = 2) -> Optional[Dict[str, Any]]:
        """Reset the Webots simulation.
        
        Args:
            team_size: Number of agents per team
            
        Returns:
            Initial state dictionary or None if failed
        """
        # Check if using mock connection
        if hasattr(self.connection, 'reset_simulation'):
            return self.connection.reset_simulation(team_size)
        
        # Otherwise use real connection
        request = {
            'command': 'reset',
            'params': {
                'team_size': team_size
            }
        }
        
        response = self.connection.request_response(request, timeout=10.0)
        
        if response and response.get('status') == 'ok':
            return response.get('state', {})
        
        logging.error("Failed to reset simulation")
        return None
    
    def step_simulation(self, actions: Dict[str, List[Dict]]) -> Optional[Dict[str, Any]]:
        """Step the simulation with actions.
        
        Args:
            actions: Dictionary of actions for each team
            
        Returns:
            New state dictionary or None if failed
        """
        # Check if using mock connection
        if hasattr(self.connection, 'step_simulation'):
            return self.connection.step_simulation(actions)
        
        # Otherwise use real connection
        request = {
            'command': 'step',
            'params': {
                'actions': actions
            }
        }
        
        response = self.connection.request_response(request, timeout=5.0)
        
        if response and response.get('status') == 'ok':
            return response.get('state', {})
        
        logging.error("Failed to step simulation")
        return None
    
    def get_observations(self) -> Optional[Dict[str, Any]]:
        """Get current observations from all agents.
        
        Returns:
            Observations dictionary or None if failed
        """
        # Check if using mock connection
        if hasattr(self.connection, 'get_observations'):
            return self.connection.get_observations()
        
        # Otherwise use real connection
        request = {
            'command': 'get_observations',
            'params': {}
        }
        
        response = self.connection.request_response(request, timeout=2.0)
        
        if response and response.get('status') == 'ok':
            return response.get('observations', {})
        
        return None
    
    def get_game_state(self) -> Optional[Dict[str, Any]]:
        """Get current game state.
        
        Returns:
            Game state dictionary or None if failed
        """
        # Check if using mock connection
        if hasattr(self.connection, 'get_game_state'):
            return self.connection.get_game_state()
        
        # Otherwise use real connection
        request = {
            'command': 'get_game_state',
            'params': {}
        }
        
        response = self.connection.request_response(request, timeout=2.0)
        
        if response and response.get('status') == 'ok':
            return response.get('game_state', {})
        
        return None


class MockWebotsConnection:
    """Mock Webots connection for testing without Webots running."""
    
    def __init__(self, team_size: int = 2):
        """Initialize mock connection.
        
        Args:
            team_size: Number of agents per team
        """
        self.team_size = team_size
        self.timestep = 0
        self.phase = 'prep'
        self.connected = True
        
        # Mock agent positions
        self.hider_positions = [[float(-8 + i*2), 0, 1] for i in range(team_size)]
        self.seeker_positions = [[float(8 + i*2), 0, 1] for i in range(team_size)]
        
        logging.info("Using MOCK Webots connection (no actual Webots)")
    
    def connect(self) -> bool:
        """Mock connect."""
        self.connected = True
        return True
    
    def disconnect(self):
        """Mock disconnect."""
        self.connected = False
    
    def reset_simulation(self, team_size: int = 2) -> Dict[str, Any]:
        """Mock reset."""
        self.team_size = team_size
        self.timestep = 0
        self.phase = 'prep'
        
        # Reset positions
        self.hider_positions = [[float(-8 + i*2), 0, 1] for i in range(team_size)]
        self.seeker_positions = [[float(8 + i*2), 0, 1] for i in range(team_size)]
        
        return self._get_mock_state()
    
    def step_simulation(self, actions: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """Mock step."""
        self.timestep += 1
        
        # Update phase
        if self.timestep > 45 * 60:  # After prep phase (45 seconds at 60 FPS)
            self.phase = 'seek'
        
        # Simple physics: update positions based on velocity actions
        if 'hiders' in actions:
            for i, action in enumerate(actions['hiders']):
                if i < len(self.hider_positions):
                    vel = action.get('velocity', [0, 0, 0])
                    for j in range(3):
                        self.hider_positions[i][j] += vel[j] * 0.016  # dt = 16ms
        
        if 'seekers' in actions and self.phase == 'seek':
            for i, action in enumerate(actions['seekers']):
                if i < len(self.seeker_positions):
                    vel = action.get('velocity', [0, 0, 0])
                    for j in range(3):
                        self.seeker_positions[i][j] += vel[j] * 0.016
        
        return self._get_mock_state()
    
    def get_observations(self) -> Dict[str, Any]:
        """Mock get observations."""
        return self._get_mock_state()
    
    def get_game_state(self) -> Dict[str, Any]:
        """Mock get game state."""
        return {
            'phase': self.phase,
            'timestep': self.timestep,
            'time_remaining': max(0, (300 * 60 - self.timestep) / 60.0),
            'hiders_caught': 0,
            'game_over': False,
            'winner': None,
        }
    
    def _get_mock_state(self) -> Dict[str, Any]:
        """Generate mock state."""
        hider_obs = []
        for i, pos in enumerate(self.hider_positions):
            hider_obs.append({
                'agent_id': i,
                'team': 'hider',
                'position': pos,
                'velocity': [0, 0, 0],
                'visible_agents': [],
                'visible_objects': [],
                'distance_sensors': [5.0] * 8,
                'phase': self.phase,
                'time_remaining': max(0, (300 * 60 - self.timestep) / 60.0),
                'caught': False,
                'team_size': self.team_size,
            })
        
        seeker_obs = []
        for i, pos in enumerate(self.seeker_positions):
            seeker_obs.append({
                'agent_id': i,
                'team': 'seeker',
                'position': pos,
                'velocity': [0, 0, 0],
                'visible_agents': [],
                'visible_objects': [],
                'distance_sensors': [5.0] * 8,
                'phase': self.phase,
                'time_remaining': max(0, (300 * 60 - self.timestep) / 60.0),
                'num_caught': 0,
                'team_size': self.team_size,
            })
        
        return {
            'hiders': hider_obs,
            'seekers': seeker_obs,
            'game_state': self.get_game_state(),
        }


def create_webots_bridge(use_mock: bool = False, **kwargs) -> WebotsEnvironmentBridge:
    """Factory function to create Webots bridge.
    
    Args:
        use_mock: Whether to use mock connection (for testing)
        **kwargs: Additional arguments for bridge
        
    Returns:
        WebotsEnvironmentBridge instance
    """
    if use_mock:
        # Return mock connection wrapped in bridge interface
        mock = MockWebotsConnection(team_size=kwargs.get('team_size', 2))
        bridge = WebotsEnvironmentBridge()
        bridge.connection = mock
        bridge.connected = True
        return bridge
    else:
        return WebotsEnvironmentBridge(
            host=kwargs.get('host', 'localhost'),
            port=kwargs.get('port', 10020)
        )

