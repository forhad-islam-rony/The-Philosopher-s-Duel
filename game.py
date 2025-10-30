"""
The Philosopher's Duel - Core Mechanics Implementation
AI Lab Project - Board Setup, Pieces, and Basic Movement

Author: [Your Name]
Course: Artificial Intelligence Lab
"""

import pygame
import math
from enum import Enum
from dataclasses import dataclass
from typing import List, Tuple, Optional
import heapq

# Initialize Pygame
pygame.init()

# ==================== CONSTANTS ====================
SCREEN_WIDTH = 1400
SCREEN_HEIGHT = 850
BOARD_SIZE = 10
CELL_SIZE = 65
BOARD_OFFSET_X = (SCREEN_WIDTH - (BOARD_SIZE * CELL_SIZE)) // 2  # Center the board
BOARD_OFFSET_Y = 110

# Enhanced Color Palette for Beautiful UI
COLOR_BG = (15, 5, 30)  # Deep cosmic purple
COLOR_BG_GRADIENT = (25, 15, 45)  # Lighter purple for gradient
COLOR_GRID = (100, 70, 200)  # Mystic purple glow
COLOR_GRID_GLOW = (150, 120, 255)  # Brighter glow

# Zone Colors - More vibrant and eye-soothing
COLOR_NORMAL_CELL = (25, 20, 45)  # Dark mystical blue
COLOR_NORMAL_CELL_ALT = (30, 25, 50)  # Checkerboard pattern
COLOR_POWER_ZONE = (255, 200, 50)  # Bright gold
COLOR_POWER_ZONE_GLOW = (255, 230, 100)  # Golden glow
COLOR_PARADOX_ZONE = (180, 100, 255)  # Vibrant purple
COLOR_PARADOX_ZONE_GLOW = (220, 150, 255)  # Purple glow

# Player Colors - More saturated
COLOR_BLUE_AI = (50, 150, 255)  # Bright blue
COLOR_BLUE_GLOW = (100, 180, 255)  # Blue glow
COLOR_RED_AI = (255, 70, 70)  # Bright red
COLOR_RED_GLOW = (255, 120, 120)  # Red glow

# UI Colors
COLOR_HIGHLIGHT = (0, 255, 200)  # Cyan highlight
COLOR_HIGHLIGHT_GLOW = (100, 255, 230)  # Cyan glow
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_SHADOW = (50, 50, 80)
COLOR_PANEL_BG = (20, 15, 40)  # Panel background
COLOR_PANEL_BORDER = (120, 90, 220)  # Panel border

# Animation & Effects
GLOW_PULSE_SPEED = 0.05
PARTICLE_COUNT = 3

# FPS
FPS = 60

# ==================== ENUMS ====================
class PieceType(Enum):
    MASTER = "Master Philosopher"
    LOGICIAN = "Logician"
    DEBATER = "Debater"
    SCHOLAR = "Scholar"

class ZoneType(Enum):
    NORMAL = 0
    POWER = 1
    PARADOX = 2

class ParadoxEffect(Enum):
    TELEPORT = "Teleport"
    STRENGTH_REVERSE = "Strength Reverse"
    MOVEMENT_FREEZE = "Movement Freeze"
    DOUBLE_MOVE = "Double Move"

class Player(Enum):
    BLUE = 1
    RED = 2

# ==================== A* PATHFINDING ====================
class AStarNode:
    """Node for A* pathfinding algorithm"""
    def __init__(self, position, g_cost, h_cost, parent=None):
        self.position = position
        self.g_cost = g_cost  # Cost from start to current node
        self.h_cost = h_cost  # Heuristic cost to goal (Manhattan distance)
        self.f_cost = g_cost + h_cost  # Total cost
        self.parent = parent
    
    def __lt__(self, other):
        return self.f_cost < other.f_cost
    
    def __eq__(self, other):
        return self.position == other.position
    
    def __hash__(self):
        return hash(self.position)

def manhattan_distance(pos1, pos2):
    """Calculate Manhattan distance between two positions"""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

def find_path_astar(start_pos, goal_pos, board, current_player):
    """
    A* pathfinding algorithm for piece movement
    
    Args:
        start_pos: Tuple (row, col) - starting position
        goal_pos: Tuple (row, col) - goal position
        board: Board object - game board
        current_player: Player - current player (to identify enemies)
    
    Returns:
        List of positions forming the path, or None if no path exists
    """
    # Convert to tuples for consistency
    start = (start_pos[0], start_pos[1]) if hasattr(start_pos, '__getitem__') else (start_pos.row, start_pos.col)
    goal = (goal_pos[0], goal_pos[1]) if hasattr(goal_pos, '__getitem__') else (goal_pos.row, goal_pos.col)
    
    # Check if goal is valid
    if not (0 <= goal[0] < 10 and 0 <= goal[1] < 10):
        return None
    
    # Initialize open and closed sets
    open_set = []
    closed_set = set()
    
    # Create start node
    start_node = AStarNode(start, 0, manhattan_distance(start, goal))
    heapq.heappush(open_set, start_node)
    
    # Track all nodes for path reconstruction
    all_nodes = {start: start_node}
    
    while open_set:
        # Get node with lowest f_cost
        current_node = heapq.heappop(open_set)
        
        # Goal reached
        if current_node.position == goal:
            # Reconstruct path
            path = []
            node = current_node
            while node:
                path.append(node.position)
                node = node.parent
            return list(reversed(path))
        
        # Add to closed set
        closed_set.add(current_node.position)
        
        # Explore neighbors (8 directions)
        directions = [
            (0, 1), (1, 0), (0, -1), (-1, 0),  # Cardinal
            (1, 1), (1, -1), (-1, 1), (-1, -1)  # Diagonal
        ]
        
        for dx, dy in directions:
            neighbor_pos = (current_node.position[0] + dx, current_node.position[1] + dy)
            
            # Check bounds
            if not (0 <= neighbor_pos[0] < 10 and 0 <= neighbor_pos[1] < 10):
                continue
            
            # Skip if in closed set
            if neighbor_pos in closed_set:
                continue
            
            # Calculate movement cost
            move_cost = 1
            
            # Check if there's a piece at this position (convert tuple to Position)
            piece_at_pos = board.get_piece_at(Position(neighbor_pos[0], neighbor_pos[1]))
            
            if piece_at_pos and piece_at_pos.alive:
                # Can't move through own pieces
                if piece_at_pos.player == current_player:
                    continue
                # Enemy zone costs more (discourage moving near enemies unless necessary)
                else:
                    move_cost += 2
            
            # Calculate costs
            g_cost = current_node.g_cost + move_cost
            h_cost = manhattan_distance(neighbor_pos, goal)
            
            # Check if this neighbor is already in open set with better cost
            if neighbor_pos in all_nodes:
                existing_node = all_nodes[neighbor_pos]
                if g_cost >= existing_node.g_cost:
                    continue  # Not a better path
                # Remove old node from open set (will add new one)
                if existing_node in open_set:
                    open_set.remove(existing_node)
                    heapq.heapify(open_set)
            
            # Create new node
            neighbor_node = AStarNode(neighbor_pos, g_cost, h_cost, current_node)
            all_nodes[neighbor_pos] = neighbor_node
            heapq.heappush(open_set, neighbor_node)
    
    # No path found
    return None

# ==================== DATA CLASSES ====================
@dataclass
class Position:
    row: int
    col: int
    
    def __eq__(self, other):
        return self.row == other.row and self.col == other.col
    
    def __hash__(self):
        return hash((self.row, self.col))
    
    def __repr__(self):
        return f"({self.row}, {self.col})"

# ==================== PIECE CLASS ====================
class Piece:
    """Represents a game piece (philosopher)"""
    
    # Piece statistics
    PIECE_STATS = {
        PieceType.MASTER: {
            'strength': 10,
            'move_range': 1,
            'directions': [(0,1), (1,0), (0,-1), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)]  # 8 directions, 1 cell
        },
        PieceType.LOGICIAN: {
            'strength': 7,
            'move_range': 1,
            # Diagonal (both forward diagonals) + straight forward = 3 directions for Blue (will flip for Red)
            # For Blue (moving down): forward = (1,0), forward-left diagonal = (1,-1), forward-right diagonal = (1,1)
            # We also need backward diagonals for complete diagonal movement
            'directions': [(1,1), (1,-1), (1,0), (-1,1), (-1,-1)]  # All diagonals + forward, 1 cell each
        },
        PieceType.DEBATER: {
            'strength': 5,
            'move_range': 2,
            'directions': [(0,1), (1,0), (0,-1), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)]  # All 8 directions, up to 2 cells
        },
        PieceType.SCHOLAR: {
            'strength': 4,
            'move_range': 2,
            'directions': [(0,1), (1,0), (0,-1), (-1,0)]  # Horizontal + Vertical only, up to 2 cells
        }
    }
    
    def __init__(self, piece_type: PieceType, player: Player, position: Position):
        self.type = piece_type
        self.player = player
        self.position = position
        self.strength = self.PIECE_STATS[piece_type]['strength']
        self.base_strength = self.strength
        self.move_range = self.PIECE_STATS[piece_type]['move_range']
        self.directions = self.PIECE_STATS[piece_type]['directions']
        self.is_merged = False
        self.merge_count = 1  # How many pieces merged together
        self.alive = True
        self.morale = 0  # For fuzzy logic
        self.has_shield = False  # Scholar's shield from Power Zone
        self.shield_turns_remaining = 0  # Shield lasts 1 turn
        # Paradox Zone effects
        self.is_frozen = False  # Movement freeze effect
        self.frozen_turns_remaining = 0
        self.has_double_move = False  # Double move effect
        self.double_move_turns_remaining = 0
        self.strength_reversed = False  # Strength reverse effect
        
    def get_symbol(self) -> str:
        """Return symbol for display"""
        symbols = {
            PieceType.MASTER: "👑",      # Crown - Most important
            PieceType.LOGICIAN: "🧠",    # Brain - Strong intellect
            PieceType.DEBATER: "⚡",     # Lightning - Fast/flexible
            PieceType.SCHOLAR: "📚"      # Books - Knowledge/defensive
        }
        return symbols[self.type]

    def get_accent_color(self) -> tuple:
        """Return a small accent color for piece type to aid identification"""
        accents = {
            PieceType.MASTER: (255, 215, 0),      # Gold
            PieceType.LOGICIAN: (120, 200, 255),  # Light cyan
            PieceType.DEBATER: (180, 255, 180),   # Mint green
            PieceType.SCHOLAR: (255, 200, 220)    # Soft pink
        }
        return accents[self.type]
    
    def get_color(self) -> tuple:
        """Return piece color based on player"""
        return COLOR_BLUE_AI if self.player == Player.BLUE else COLOR_RED_AI
    
    def __repr__(self):
        return f"{self.player.name} {self.type.name} at {self.position}"

# ==================== BOARD CLASS ====================
class Board:
    """Game board with zones and pieces"""
    
    def __init__(self):
        self.size = BOARD_SIZE
        # Initialize zones (0 = normal, 1 = power, 2 = paradox)
        self.zones = [[ZoneType.NORMAL for _ in range(self.size)] for _ in range(self.size)]
        self.pieces = []
        # Paradox Zone effects tracking
        self.paradox_effects = {}  # {(row, col): ParadoxEffect}
        self.setup_zones()
        self.setup_pieces()
        self.randomize_paradox_effects()  # Initialize random effects
        
    def setup_zones(self):
        """Setup special zones on board - Enhanced strategic layout"""
        
        # Power Zones - 4 corners (শক্তি অঞ্চল)
        # Benefits: +3 Strength, Special abilities unlock here
        power_positions = [
            (0, 0), (0, 9), (9, 0), (9, 9)  # 4 corners only
        ]
        for row, col in power_positions:
            self.zones[row][col] = ZoneType.POWER
        
        # Paradox Zones - 2 zones in center (প্যারাডক্স অঞ্চল)
        # Random unpredictable effects that change each turn
        paradox_positions = [
            (4, 4), (5, 5)  # Center diagonal positions - only 2 zones
        ]
        for row, col in paradox_positions:
            self.zones[row][col] = ZoneType.PARADOX
    
    def randomize_paradox_effects(self):
        """Randomize effects for all Paradox Zones"""
        import random
        
        # Find all paradox zones
        for row in range(self.size):
            for col in range(self.size):
                if self.zones[row][col] == ZoneType.PARADOX:
                    # Assign random effect to this zone
                    effect = random.choice(list(ParadoxEffect))
                    self.paradox_effects[(row, col)] = effect
    
    def get_paradox_effect(self, position: Position) -> Optional[ParadoxEffect]:
        """Get the current effect of a Paradox Zone"""
        return self.paradox_effects.get((position.row, position.col))
    
    def setup_pieces(self):
        """
        Setup initial piece positions - 9 pieces per player
        1x Master (মাস্টার) 👑
        2x Logician (যুক্তিবিদ) 🎓
        3x Debater (বিতার্কিক) 💬
        3x Scholar (পণ্ডিত) 📚
        """
        # Blue (top) - Row 0 and Row 1
        # Row 0: [Scholar][Debater][Logician][Master][Logician][Debater][Scholar] - 7 pieces
        # Row 1: [Scholar][Debater][ ][ ][ ][ ][ ][ ] - 2 pieces
        # Total: 1 Master + 2 Logician + 3 Debater + 3 Scholar = 9 pieces
        
        blue_positions = [
            # Row 0 (back row) - 7 pieces
            (PieceType.SCHOLAR, 0, 1),
            (PieceType.DEBATER, 0, 2),
            (PieceType.LOGICIAN, 0, 3),
            (PieceType.MASTER, 0, 4),
            (PieceType.LOGICIAN, 0, 5),
            (PieceType.DEBATER, 0, 6),
            (PieceType.SCHOLAR, 0, 7),
            # Row 1 (front row) - 2 pieces
            (PieceType.SCHOLAR, 1, 1),
            (PieceType.DEBATER, 1, 7)
        ]

        for piece_type, row, col in blue_positions:
            piece = Piece(piece_type, Player.BLUE, Position(row, col))
            self.pieces.append(piece)

        # Red (bottom) - Row 9 and Row 8 (mirrored)
        # Row 9: [Scholar][Debater][Logician][Master][Logician][Debater][Scholar] - 7 pieces
        # Row 8: [ ][ ][ ][ ][ ][ ][Debater][Scholar] - 2 pieces
        # Total: 1 Master + 2 Logician + 3 Debater + 3 Scholar = 9 pieces
        
        red_positions = [
            # Row 9 (back row) - 7 pieces
            (PieceType.SCHOLAR, 9, 8),
            (PieceType.DEBATER, 9, 7),
            (PieceType.LOGICIAN, 9, 6),
            (PieceType.MASTER, 9, 5),
            (PieceType.LOGICIAN, 9, 4),
            (PieceType.DEBATER, 9, 3),
            (PieceType.SCHOLAR, 9, 2),
            # Row 8 (front row) - 2 pieces
            (PieceType.DEBATER, 8, 2),
            (PieceType.SCHOLAR, 8, 8)
        ]

        for piece_type, row, col in red_positions:
            piece = Piece(piece_type, Player.RED, Position(row, col))
            self.pieces.append(piece)
    
    def get_piece_at(self, position: Position) -> Optional[Piece]:
        """Get piece at given position"""
        for piece in self.pieces:
            if piece.alive and piece.position == position:
                return piece
        return None
    
    def is_valid_position(self, position: Position) -> bool:
        """Check if position is within board bounds"""
        return 0 <= position.row < self.size and 0 <= position.col < self.size
    
    def get_zone_type(self, position: Position) -> ZoneType:
        """Get zone type at position"""
        if self.is_valid_position(position):
            return self.zones[position.row][position.col]
        return ZoneType.NORMAL
    
    def move_piece(self, piece: Piece, new_position: Position) -> bool:
        """Move piece to new position if valid"""
        if not self.is_valid_position(new_position):
            return False
        
        target_piece = self.get_piece_at(new_position)
        if target_piece and target_piece.player == piece.player:
            return False  # Can't move to friendly piece
        
        piece.position = new_position
        return True

# ==================== A* PATHFINDING ====================
class AStarPathfinder:
    """A* algorithm for finding optimal path"""
    
    @staticmethod
    def heuristic(pos1: Position, pos2: Position) -> float:
        """Manhattan distance heuristic"""
        return abs(pos1.row - pos2.row) + abs(pos1.col - pos2.col)
    
    @staticmethod
    def get_neighbors(position: Position, board: Board, piece: Piece) -> List[Position]:
        """Get valid neighboring positions"""
        neighbors = []
        
        # Adjust directions based on player (Red moves upward, Blue moves downward)
        directions = piece.directions.copy()
        if piece.player == Player.RED:
            # Flip vertical directions for Red player
            directions = [(dr * -1 if dr != 0 else 0, dc) for dr, dc in directions]
        
        for dr, dc in directions:
            new_row = position.row + dr
            new_col = position.col + dc
            new_pos = Position(new_row, new_col)
            
            if board.is_valid_position(new_pos):
                target_piece = board.get_piece_at(new_pos)
                # Can move to empty or enemy piece
                if not target_piece or target_piece.player != piece.player:
                    neighbors.append(new_pos)
        
        return neighbors
    
    @staticmethod
    def find_path(start: Position, goal: Position, board: Board, piece: Piece) -> Optional[List[Position]]:
        """Find shortest path using A* algorithm"""
        
        # Priority queue: (f_score, counter, position, path)
        counter = 0
        open_set = [(0, counter, start, [start])]
        closed_set = set()
        g_scores = {start: 0}
        
        while open_set:
            current_f, _, current_pos, path = heapq.heappop(open_set)
            
            if current_pos == goal:
                return path
            
            if current_pos in closed_set:
                continue
            
            closed_set.add(current_pos)
            
            # Check if path length exceeds move range
            if len(path) > piece.move_range:
                continue
            
            neighbors = AStarPathfinder.get_neighbors(current_pos, board, piece)
            
            for neighbor in neighbors:
                if neighbor in closed_set:
                    continue
                
                # Calculate costs
                movement_cost = 1
                
                # Extra cost for enemy-controlled zones (simple heuristic)
                zone_type = board.get_zone_type(neighbor)
                if zone_type == ZoneType.PARADOX:
                    movement_cost += 2  # Avoid paradox zones in pathfinding
                
                tentative_g = g_scores[current_pos] + movement_cost
                
                if neighbor not in g_scores or tentative_g < g_scores[neighbor]:
                    g_scores[neighbor] = tentative_g
                    f_score = tentative_g + AStarPathfinder.heuristic(neighbor, goal)
                    
                    counter += 1
                    new_path = path + [neighbor]
                    heapq.heappush(open_set, (f_score, counter, neighbor, new_path))
        
        return None  # No path found

# ==================== AI SYSTEM WITH MINIMAX + ALPHA-BETA ====================
class AIPlayer:
    """AI player using Minimax with Alpha-Beta pruning"""
    
    def __init__(self, player: Player, difficulty: int = 3):
        self.player = player
        self.max_depth = difficulty  # 3 ply depth (faster, still strategic)
        self.nodes_evaluated = 0
        self.transposition_table = {}  # Cache for board positions
        
    def get_board_hash(self, game_state: 'GameState') -> int:
        """Generate hash for board state (for transposition table)"""
        pieces_data = []
        for piece in game_state.board.pieces:
            if piece.alive:
                pieces_data.append((
                    piece.type.value,
                    piece.player.value,
                    piece.position.row,
                    piece.position.col,
                    int(piece.strength),
                    piece.is_merged
                ))
        return hash((tuple(sorted(pieces_data)), game_state.current_player.value))
    
    def _count_threats(self, game_state: 'GameState', piece: Piece) -> int:
        """Count how many enemy pieces threaten this piece (Fuzzy membership in 'danger')"""
        threats = 0
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
            adj_pos = Position(piece.position.row + dr, piece.position.col + dc)
            if game_state.board.is_valid_position(adj_pos):
                adj_piece = game_state.board.get_piece_at(adj_pos)
                if adj_piece and adj_piece.alive and adj_piece.player != piece.player:
                    # Check if enemy is stronger
                    if adj_piece.strength >= piece.strength:
                        threats += 1
        return threats
    
    def _count_friendly_adjacent(self, game_state: 'GameState', piece: Piece) -> int:
        """Count friendly pieces adjacent to this piece (Support value)"""
        support = 0
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
            adj_pos = Position(piece.position.row + dr, piece.position.col + dc)
            if game_state.board.is_valid_position(adj_pos):
                adj_piece = game_state.board.get_piece_at(adj_pos)
                if adj_piece and adj_piece.alive and adj_piece.player == piece.player:
                    support += 1
        return support
    
    def _copy_piece(self, piece: Piece) -> Piece:
        """Create a shallow copy of a piece"""
        new_piece = Piece(piece.type, piece.player, Position(piece.position.row, piece.position.col))
        new_piece.alive = piece.alive
        new_piece.strength = piece.strength
        new_piece.is_merged = piece.is_merged
        new_piece.has_shield = piece.has_shield
        new_piece.shield_turns_remaining = piece.shield_turns_remaining
        return new_piece
        
    def evaluate_board(self, game_state: 'GameState') -> float:
        """
        IMPROVED Fuzzy Logic Evaluation
        Uses membership functions for position quality, safety, and support
        """
        score = 0.0
        
        # Base piece values
        piece_values = {
            PieceType.MASTER: 1000,
            PieceType.LOGICIAN: 70,
            PieceType.DEBATER: 50,
            PieceType.SCHOLAR: 40
        }
        
        my_master = None
        enemy_master = None
        controlled_power_zones = 0
        
        for piece in game_state.board.pieces:
            if not piece.alive:
                continue
            
            # Track masters
            if piece.type == PieceType.MASTER:
                if piece.player == self.player:
                    my_master = piece
                else:
                    enemy_master = piece
            
            piece_value = piece_values[piece.type]
            position_bonus = 0
            
            # === FUZZY LOGIC: Strength Value ===
            piece_value += piece.strength * 5
            
            # === FUZZY LOGIC: Position Value (Membership Functions) ===
            zone = game_state.board.get_zone_type(piece.position)
            center_distance = abs(piece.position.row - 4.5) + abs(piece.position.col - 4.5)
            
            # Power Zone membership (HIGH value)
            if zone == ZoneType.POWER:
                position_bonus += 30  # High membership in "good position"
                if piece.player == self.player:
                    controlled_power_zones += 1
                # Ability bonus
                if piece.type == PieceType.LOGICIAN:
                    position_bonus += 10
                elif piece.type == PieceType.DEBATER:
                    position_bonus += 8
                elif piece.type == PieceType.SCHOLAR and not piece.has_shield:
                    position_bonus += 12
            # Center control membership (MEDIUM value)
            elif center_distance < 3:
                position_bonus += 15  # Medium membership in "good position"
            # Paradox zone (LOW value)
            elif zone == ZoneType.PARADOX:
                position_bonus += 5
            
            # === FUZZY LOGIC: Safety Value (Threat Assessment) ===
            threats = self._count_threats(game_state, piece)
            if threats == 0:
                position_bonus += 10  # Safe (high membership in "safe")
            elif threats == 1:
                position_bonus += 0   # Uncertain (medium membership)
            else:
                position_bonus -= 15  # Danger! (high membership in "danger")
            
            # === FUZZY LOGIC: Support Value (Friendly Adjacent) ===
            support = self._count_friendly_adjacent(game_state, piece)
            position_bonus += support * 8  # Each friendly neighbor adds support
            
            # Shield bonus
            if piece.has_shield:
                piece_value += 15
            
            # Merge bonus (controlled)
            if piece.is_merged:
                piece_value += 10
            
            # Apply to score based on player
            if piece.player == self.player:
                score += piece_value + position_bonus
            else:
                score -= piece_value + position_bonus
        
        # === FUZZY LOGIC: Control Value ===
        score += controlled_power_zones * 25  # Power zone control is valuable
        
        # === FUZZY LOGIC: Master Safety (CRITICAL) ===
        if my_master:
            master_threats = self._count_threats(game_state, my_master)
            if master_threats >= 2:
                score -= 100  # Master in serious danger!
            elif master_threats == 1:
                score -= 30   # Master threatened
            else:
                score += 20   # Master safe
        
        if enemy_master:
            enemy_master_threats = self._count_threats(game_state, enemy_master)
            if enemy_master_threats >= 2:
                score += 80   # Enemy master in danger (good for us!)
            elif enemy_master_threats == 1:
                score += 25
        
        # Piece count advantage
        my_pieces = sum(1 for p in game_state.board.pieces if p.alive and p.player == self.player)
        enemy_pieces = sum(1 for p in game_state.board.pieces if p.alive and p.player != self.player)
        score += (my_pieces - enemy_pieces) * 50
        
        # Over-merge penalty
        my_merged = sum(1 for p in game_state.board.pieces if p.alive and p.player == self.player and p.is_merged)
        if my_pieces > 0 and my_merged > my_pieces * 0.5:
            score -= 30
        
        # Check for game over
        if game_state.game_over:
            if game_state.winner == self.player:
                return 100000  # Win
            else:
                return -100000  # Loss
        
        return score
    
    def get_all_possible_actions(self, game_state: 'GameState') -> List[dict]:
        """Get all possible actions (moves, merges, splits, attacks)"""
        actions = []
        
        for piece in game_state.board.pieces:
            if not piece.alive or piece.player != self.player:
                continue
            
            # Regular moves
            valid_moves = game_state.get_valid_moves(piece)
            for move_pos in valid_moves:
                target = game_state.board.get_piece_at(move_pos)
                if target and target.player != self.player:
                    # Attack move
                    actions.append({
                        'type': 'attack',
                        'piece': piece,
                        'target': move_pos
                    })
                else:
                    # Regular move
                    actions.append({
                        'type': 'move',
                        'piece': piece,
                        'target': move_pos
                    })
            
            # Merge actions - VERY RESTRICTED to prevent merge spam
            # Only merge when there's a CLEAR tactical advantage
            if game_state.can_merge(piece) and game_state.turn_number > 5:
                enemies_nearby = game_state.get_adjacent_enemies(piece)
                zone = game_state.board.get_zone_type(piece.position)
                
                # ONLY merge if:
                # 1. Enemy is adjacent AND we're weak, OR
                # 2. We're in a POWER zone with enemies nearby
                if (enemies_nearby and piece.strength < 7) or (zone == ZoneType.POWER and len(enemies_nearby) >= 2):
                    actions.append({
                        'type': 'merge',
                        'piece': piece
                    })
            
            # Split actions - ONLY when strategic (avoid split spam)
            if piece.is_merged and game_state.turn_number > 8:
                # Only split if no enemies nearby (spreading out safely)
                enemies_nearby = game_state.get_adjacent_enemies(piece)
                if not enemies_nearby:
                    actions.append({
                        'type': 'split',
                        'piece': piece
                    })
            
            # Power Zone special abilities
            zone = game_state.board.get_zone_type(piece.position)
            if zone == ZoneType.POWER:
                if piece.type == PieceType.LOGICIAN:
                    # Extended attack
                    extended_targets = game_state.get_extended_attack_range(piece)
                    for target_pos in extended_targets:
                        actions.append({
                            'type': 'logician_ability',
                            'piece': piece,
                            'target': target_pos
                        })
                elif piece.type == PieceType.DEBATER:
                    # Push ability
                    enemies = game_state.get_adjacent_enemies(piece)
                    if enemies:
                        actions.append({
                            'type': 'debater_ability',
                            'piece': piece
                        })
                elif piece.type == PieceType.SCHOLAR:
                    # Shield ability - only add if not stalling
                    # Don't use shield if no combat for 3+ turns (avoid defensive stalling)
                    if not piece.has_shield and game_state.turns_without_combat < 3:
                        actions.append({
                            'type': 'scholar_ability',
                            'piece': piece
                        })
        
        # If no valid actions and stuck, force aggressive play
        if not actions and game_state.turns_without_combat >= 5:
            # Force pieces to move toward center or enemy
            for piece in game_state.board.pieces:
                if not piece.alive or piece.player != self.player:
                    continue
                valid_moves = game_state.get_valid_moves(piece)
                if valid_moves:
                    # Pick move closest to center or enemy
                    best_move = min(valid_moves, key=lambda p: abs(p.row - 4.5) + abs(p.col - 4.5))
                    actions.append({
                        'type': 'move',
                        'piece': piece,
                        'target': best_move
                    })
        
        return actions
    
    def apply_action(self, game_state: 'GameState', action: dict) -> 'GameState':
        """Apply action to a LIGHTWEIGHT copy of game state"""
        # Create new game state with only essential data (much faster than deepcopy)
        new_state = GameState(ai_mode=False)  # Don't copy AI objects
        
        # Copy board pieces (shallow copy is enough)
        new_state.board.pieces = [self._copy_piece(p) for p in game_state.board.pieces]
        new_state.current_player = game_state.current_player
        new_state.game_over = game_state.game_over
        new_state.winner = game_state.winner
        new_state.turn_number = game_state.turn_number
        new_state.actions_remaining = game_state.actions_remaining
        new_state.turns_without_combat = game_state.turns_without_combat
        
        # Find corresponding piece in new state
        piece_pos = action['piece'].position
        piece = new_state.board.get_piece_at(piece_pos)
        
        if not piece:
            # Piece not found, return original state
            return new_state
        
        if action['type'] == 'move':
            new_state.board.move_piece(piece, action['target'])
            new_state.actions_remaining -= 1
        elif action['type'] == 'attack':
            target = new_state.board.get_piece_at(action['target'])
            if target:
                new_state.resolve_combat(piece, target)
                new_state.actions_remaining -= 1
        elif action['type'] == 'merge':
            # Find adjacent same-type piece
            adjacent = []
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
                adj_pos = Position(piece.position.row + dr, piece.position.col + dc)
                if new_state.board.is_valid_position(adj_pos):
                    adj_piece = new_state.board.get_piece_at(adj_pos)
                    if (adj_piece and adj_piece.alive and 
                        adj_piece.player == piece.player and 
                        adj_piece.type == piece.type and 
                        not adj_piece.is_merged and not piece.is_merged):
                        adjacent.append(adj_piece)
            
            if adjacent:
                # Merge with first valid adjacent piece
                target_piece = adjacent[0]
                piece.strength = piece.base_strength + target_piece.base_strength
                piece.is_merged = True
                piece.movement_range += 1
                target_piece.alive = False
                new_state.actions_remaining = 0  # Merge ends turn
        elif action['type'] == 'split':
            if piece.is_merged and piece.strength >= 8:
                # Create split piece
                split_strength = piece.strength // 2
                piece.strength = split_strength
                piece.is_merged = False
                piece.movement_range -= 1
                
                # Find valid position for split piece
                for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                    split_pos = Position(piece.position.row + dr, piece.position.col + dc)
                    if (new_state.board.is_valid_position(split_pos) and 
                        not new_state.board.get_piece_at(split_pos)):
                        # Create new piece at split position
                        split_piece = Piece(piece.type, piece.player, split_pos)
                        split_piece.strength = split_strength
                        new_state.board.pieces.append(split_piece)
                        break
                new_state.actions_remaining = 0  # Split ends turn
        elif action['type'] == 'logician_ability':
            # Extended range attack
            target = new_state.board.get_piece_at(action['target'])
            if target:
                new_state.resolve_combat(piece, target)
                new_state.actions_remaining -= 1
        elif action['type'] == 'debater_ability':
            # Push enemy
            enemies = new_state.get_adjacent_enemies(piece)
            if enemies:
                enemy = enemies[0]
                dr = enemy.position.row - piece.position.row
                dc = enemy.position.col - piece.position.col
                if dr != 0:
                    dr = dr // abs(dr)
                if dc != 0:
                    dc = dc // abs(dc)
                push_pos = Position(enemy.position.row + dr, enemy.position.col + dc)
                if new_state.board.is_valid_position(push_pos) and not new_state.board.get_piece_at(push_pos):
                    new_state.board.move_piece(enemy, push_pos)
                    new_state.actions_remaining -= 1
        elif action['type'] == 'scholar_ability':
            # Create shield
            piece.has_shield = True
            piece.shield_turns_remaining = 1
            new_state.actions_remaining -= 1
        
        return new_state
    
    def minimax(self, game_state: 'GameState', depth: int, alpha: float, beta: float, maximizing: bool) -> tuple:
        """
        Optimized Minimax with Alpha-Beta pruning and Transposition Table
        Returns: (best_score, best_action)
        """
        self.nodes_evaluated += 1
        
        # Check transposition table (cache)
        board_hash = self.get_board_hash(game_state)
        if board_hash in self.transposition_table:
            cached_depth, cached_score, cached_action = self.transposition_table[board_hash]
            if cached_depth >= depth:
                return cached_score, cached_action
        
        # Terminal conditions - CRITICAL CHECK FIRST
        if game_state.game_over:
            if game_state.winner == self.player:
                return 100000, None  # Win
            elif game_state.winner:
                return -100000, None  # Loss
            else:
                return 0, None  # Draw
        
        # Depth limit reached
        if depth == 0:
            eval_score = self.evaluate_board(game_state)
            return eval_score, None
        
        # Get all possible actions
        actions = self.get_all_possible_actions(game_state)
        
        if not actions:
            # No valid actions, evaluate position
            eval_score = self.evaluate_board(game_state)
            return eval_score, None
        
        # Move ordering: prioritize high-value actions (attacks, merges)
        def action_priority(action):
            if action['type'] == 'attack':
                return 3  # Highest priority
            elif action['type'] == 'merge':
                return 2
            elif action['type'] in ['logician_ability', 'debater_ability']:
                return 2
            else:
                return 1
        
        actions.sort(key=action_priority, reverse=True)
        
        best_action = None
        
        if maximizing:
            max_eval = float('-inf')
            
            for action in actions:
                new_state = self.apply_action(game_state, action)
                eval_score, _ = self.minimax(new_state, depth - 1, alpha, beta, False)
                
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_action = action
                
                alpha = max(alpha, eval_score)
                
                # Alpha-Beta Pruning
                if beta <= alpha:
                    break  # Beta cutoff - prune remaining branches
            
            # Store in transposition table
            self.transposition_table[board_hash] = (depth, max_eval, best_action)
            return max_eval, best_action
            
        else:  # Minimizing
            min_eval = float('inf')
            
            for action in actions:
                new_state = self.apply_action(game_state, action)
                eval_score, _ = self.minimax(new_state, depth - 1, alpha, beta, True)
                
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_action = action
                
                beta = min(beta, eval_score)
                
                # Alpha-Beta Pruning
                if beta <= alpha:
                    break  # Alpha cutoff - prune remaining branches
            
            # Store in transposition table
            self.transposition_table[board_hash] = (depth, min_eval, best_action)
            return min_eval, best_action
    
    def get_best_action(self, game_state: 'GameState') -> dict:
        """Get best action using optimized Minimax with Alpha-Beta pruning"""
        self.nodes_evaluated = 0
        
        # Clear transposition table if it gets too large (memory management)
        if len(self.transposition_table) > 10000:
            self.transposition_table.clear()
        
        score, action = self.minimax(game_state, self.max_depth, float('-inf'), float('inf'), True)
        
        print(f"🤖 AI evaluated {self.nodes_evaluated} nodes. Best score: {score:.1f}")
        
        # Check for resignation based on evaluation
        game_state.check_resignation(self, score)
        
        return action
    
    def execute_action(self, game_state: 'GameState', action: dict) -> bool:
        """Execute the chosen action"""
        if not action:
            return False
        
        piece = action['piece']
        
        print(f"🤖 {self.player.name} AI: {action['type'].upper()} - {piece.type.name} at {piece.position}")
        
        if action['type'] == 'move':
            game_state.selected_piece = piece
            game_state.valid_moves = game_state.get_valid_moves(piece)
            result = game_state.make_move(action['target'])
            game_state.switch_player()  # End turn after move
            return result
        elif action['type'] == 'attack':
            game_state.selected_piece = piece
            game_state.valid_moves = game_state.get_valid_moves(piece)
            result = game_state.make_move(action['target'])
            game_state.switch_player()  # End turn after attack
            return result
        elif action['type'] == 'merge':
            result = game_state.perform_merge(piece)
            game_state.switch_player()  # End turn after merge
            return result
        elif action['type'] == 'split':
            result = game_state.perform_split(piece)
            game_state.switch_player()  # End turn after split
            return result
        elif action['type'] == 'logician_ability':
            # Extended attack from Power Zone
            target = game_state.board.get_piece_at(action['target'])
            if target:
                print(f"⚡ POWER ZONE! Logician attacks from 2 cells away!")
                game_state.resolve_combat(piece, target)
                if not target.alive:
                    game_state.board.move_piece(piece, target.position)
                game_state.actions_remaining -= 1
                game_state.check_victory()
                return True
        elif action['type'] == 'debater_ability':
            # Push enemy from Power Zone
            enemies = game_state.get_adjacent_enemies(piece)
            if enemies:
                enemy = enemies[0]
                dr = enemy.position.row - piece.position.row
                dc = enemy.position.col - piece.position.col
                if dr != 0:
                    dr = dr // abs(dr)
                if dc != 0:
                    dc = dc // abs(dc)
                push_pos = Position(enemy.position.row + dr, enemy.position.col + dc)
                if game_state.board.is_valid_position(push_pos) and not game_state.board.get_piece_at(push_pos):
                    game_state.board.move_piece(enemy, push_pos)
                    print(f"💨 POWER ZONE! Debater pushes {enemy.type.name} away!")
                    game_state.actions_remaining -= 1
                    return True
        elif action['type'] == 'scholar_ability':
            # Create shield from Power Zone
            piece.has_shield = True
            piece.shield_turns_remaining = 1
            print(f"🛡️ POWER ZONE! Scholar creates a protective shield!")
            game_state.actions_remaining -= 1
            return True
        
        return False

# ==================== GAME STATE ====================
class GameState:
    """Manages game state and rules"""
    
    def __init__(self, ai_mode=True):
        self.board = Board()
        self.current_player = Player.BLUE
        self.turn_number = 1
        self.selected_piece = None
        self.valid_moves = []
        self.game_over = False
        self.winner = None
        self.victory_type = None  # "checkmate", "domination", "resignation"
        self.move_history = []
        self.actions_remaining = 2  # Each player gets 2 actions per turn
        self.available_actions = []  # merge, split, attack options
        self.ai_mode = ai_mode
        
        # Victory condition settings
        self.max_turns_for_domination = 20  # Game evaluates domination after 20 turns
        self.resignation_threshold = -500  # If AI evaluation drops below this, consider resignation
        
        # Stalemate detection
        self.turns_without_combat = 0
        self.turns_without_movement = 0
        self.position_history = []  # Track board states
        self.max_turns_without_progress = 10  # Draw after 10 turns of no progress
        
        # Create AI players if in AI mode
        if self.ai_mode:
            self.blue_ai = AIPlayer(Player.BLUE, difficulty=3)
            self.red_ai = AIPlayer(Player.RED, difficulty=3)
        
    def select_piece(self, position: Position):
        """Select a piece at position"""
        piece = self.board.get_piece_at(position)
        
        if piece and piece.player == self.current_player and piece.alive:
            self.selected_piece = piece
            self.valid_moves = self.get_valid_moves(piece)
            self.available_actions = self.get_available_actions(piece)
        else:
            self.selected_piece = None
            self.valid_moves = []
            self.available_actions = []
    
    def get_available_actions(self, piece: Piece) -> List[str]:
        """Get available special actions for selected piece"""
        actions = []
        
        # Check for merge possibility
        if self.can_merge(piece):
            actions.append("merge")
        
        # Check for split possibility
        if piece.is_merged:
            actions.append("split")
        
        # Check for attack possibility
        enemies = self.get_adjacent_enemies(piece)
        if enemies:
            actions.append("attack")
        
        # Check for power zone ability
        zone = self.board.get_zone_type(piece.position)
        if zone == ZoneType.POWER:
            actions.append("ability")
        
        return actions
    
    def get_adjacent_enemies(self, piece: Piece) -> List[Piece]:
        """Get all enemy pieces adjacent to this piece"""
        enemies = []
        adjacent_positions = [
            Position(piece.position.row + dr, piece.position.col + dc)
            for dr, dc in [(0,1), (1,0), (0,-1), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)]
        ]
        
        for pos in adjacent_positions:
            if self.board.is_valid_position(pos):
                target = self.board.get_piece_at(pos)
                if target and target.player != piece.player:
                    enemies.append(target)
        
        return enemies
    
    def get_adjacent_allies(self, piece: Piece) -> List[Piece]:
        """Get all friendly pieces adjacent to this piece"""
        allies = []
        adjacent_positions = [
            Position(piece.position.row + dr, piece.position.col + dc)
            for dr, dc in [(0,1), (1,0), (0,-1), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)]
        ]
        
        for pos in adjacent_positions:
            if self.board.is_valid_position(pos):
                target = self.board.get_piece_at(pos)
                if target and target.player == piece.player:
                    allies.append(target)
        
        return allies
    
    def can_merge(self, piece: Piece) -> bool:
        """Check if piece can merge with adjacent same-type ally"""
        allies = self.get_adjacent_allies(piece)
        for ally in allies:
            if ally.type == piece.type and not ally.is_merged and not piece.is_merged:
                return True
        return False
    
    def calculate_combat_strength(self, piece: Piece) -> float:
        """
        Calculate final combat strength using Fuzzy Logic
        Final Strength = Base Strength + Zone Bonus + Morale + Support
        """
        final_strength = piece.strength
        
        # Zone Bonus
        zone = self.board.get_zone_type(piece.position)
        if zone == ZoneType.POWER:
            final_strength += 3
        elif zone == ZoneType.PARADOX:
            import random
            final_strength += random.randint(-2, 4)
        
        # Morale (Fuzzy Logic)
        morale = 0
        allies = self.get_adjacent_allies(piece)
        
        # Adjacent friendly pieces boost morale
        if len(allies) > 0:
            morale += 2
        
        # Master nearby boosts morale
        for ally in allies:
            if ally.type == PieceType.MASTER:
                morale += 1
                break
        
        # Low health penalty (if piece has taken damage)
        if piece.strength < piece.base_strength:
            morale -= 1
        
        final_strength += morale
        
        # Support (each adjacent ally)
        support = len(allies)
        final_strength += support
        
        return final_strength
    
    def get_valid_moves(self, piece: Piece) -> List[Position]:
        """Get all valid moves for a piece using A* pathfinding and CSP constraints"""
        valid_moves = []
        
        # Check if piece is frozen
        if piece.is_frozen:
            return []  # No moves when frozen
        
        # Constraint 1: Movement pattern and range
        directions = piece.directions.copy()
        if piece.player == Player.RED:
            directions = [(dr * -1 if dr != 0 else 0, dc) for dr, dc in directions]
        
        # Double move range if effect is active
        max_range = piece.move_range * 2 if piece.has_double_move else piece.move_range
        
        # Use A* pathfinding for better movement decisions
        for move_dist in range(1, max_range + 1):
            for dr, dc in directions:
                new_row = piece.position.row + (dr * move_dist)
                new_col = piece.position.col + (dc * move_dist)
                new_pos = Position(new_row, new_col)
                
                # Constraint 2: Board boundaries
                if not self.board.is_valid_position(new_pos):
                    continue
                
                # Use A* to find valid path
                path = find_path_astar(
                    (piece.position.row, piece.position.col),
                    (new_row, new_col),
                    self.board,
                    piece.player
                )
                
                # If A* finds a valid path within move range
                if path and len(path) - 1 <= max_range:
                    # Constraint 3: Check if path is clear (no friendly pieces blocking)
                    path_valid = True
                    for i in range(1, len(path)):  # Skip start position
                        check_pos = path[i]
                        target_piece = self.board.get_piece_at(Position(check_pos[0], check_pos[1]))
                        
                        # Can't move through friendly pieces
                        if target_piece and target_piece.alive:
                            if target_piece.player == piece.player:
                                # Friendly piece blocks the path
                                if i < len(path) - 1:  # Not the final destination
                                    path_valid = False
                                    break
                                else:  # Friendly piece at destination
                                    path_valid = False
                                    break
                    
                    if path_valid:
                        valid_moves.append(new_pos)
                else:
                    # Fallback to traditional pathfinding if A* fails
                    # Check path manually (for backward compatibility)
                    path_blocked = False
                    for dist in range(1, move_dist):
                        check_row = piece.position.row + (dr * dist)
                        check_col = piece.position.col + (dc * dist)
                        check_pos = Position(check_row, check_col)
                        if self.board.get_piece_at(check_pos):
                            path_blocked = True
                            break
                    
                    if path_blocked:
                        continue
                    
                    # Constraint 4: Can't move to friendly piece
                    target_piece = self.board.get_piece_at(new_pos)
                    if target_piece and target_piece.player == piece.player:
                        continue
                    
                    valid_moves.append(new_pos)
        
        return valid_moves
    
    def get_extended_attack_range(self, piece: Piece) -> List[Position]:
        """Get extended attack range for Logician on Power Zone (2 cells away)"""
        extended_moves = []
        
        # Get positions up to 2 cells away in piece's directions
        directions = piece.directions.copy()
        if piece.player == Player.RED:
            directions = [(dr * -1 if dr != 0 else 0, dc) for dr, dc in directions]
        
        # Check 2 cells away
        for dr, dc in directions:
            new_row = piece.position.row + (dr * 2)
            new_col = piece.position.col + (dc * 2)
            new_pos = Position(new_row, new_col)
            
            if self.board.is_valid_position(new_pos):
                target = self.board.get_piece_at(new_pos)
                if target and target.player != piece.player:
                    extended_moves.append(new_pos)
        
        return extended_moves
    
    def get_optimal_path(self, piece: Piece, destination: Position) -> Optional[List[tuple]]:
        """
        Get the optimal path for a piece to reach destination using A* algorithm
        
        Args:
            piece: The piece to move
            destination: Target position
            
        Returns:
            List of (row, col) tuples representing the path, or None if no path exists
        """
        path = find_path_astar(
            (piece.position.row, piece.position.col),
            (destination.row, destination.col),
            self.board,
            piece.player
        )
        
        if path:
            print(f"🗺️ A* Path found: {len(path)-1} steps")
            print(f"   Route: {' → '.join([f'({p[0]},{p[1]})' for p in path])}")
        
        return path
    
    def use_power_zone_ability(self, piece: Piece) -> bool:
        """Use special ability when on Power Zone"""
        zone = self.board.get_zone_type(piece.position)
        if zone != ZoneType.POWER:
            print("❌ Not on a Power Zone!")
            return False
        
        if self.actions_remaining <= 0:
            print("❌ No actions remaining!")
            return False
        
        # Logician: Extended attack range (2 cells)
        if piece.type == PieceType.LOGICIAN:
            extended_targets = self.get_extended_attack_range(piece)
            if extended_targets:
                # For AI, pick first target; for human, would show options
                target_pos = extended_targets[0]
                target = self.board.get_piece_at(target_pos)
                if target:
                    print(f"⚡ POWER ZONE ABILITY! Logician attacks from 2 cells away!")
                    self.perform_attack(piece, target)
                    return True
            else:
                print("❌ No enemies in extended range!")
                return False
        
        # Debater: Push enemy 1 cell away
        elif piece.type == PieceType.DEBATER:
            enemies = self.get_adjacent_enemies(piece)
            if enemies:
                # Push first adjacent enemy
                enemy = enemies[0]
                # Calculate push direction (away from debater)
                dr = enemy.position.row - piece.position.row
                dc = enemy.position.col - piece.position.col
                # Normalize to unit direction
                if dr != 0:
                    dr = dr // abs(dr)
                if dc != 0:
                    dc = dc // abs(dc)
                
                # New position for pushed enemy
                new_row = enemy.position.row + dr
                new_col = enemy.position.col + dc
                push_pos = Position(new_row, new_col)
                
                # Check if push position is valid and empty
                if self.board.is_valid_position(push_pos) and not self.board.get_piece_at(push_pos):
                    self.board.move_piece(enemy, push_pos)
                    print(f"💨 POWER ZONE ABILITY! Debater pushes {enemy.type.name} away!")
                    self.actions_remaining -= 1
                    return True
                else:
                    print("❌ Cannot push - no space!")
                    return False
            else:
                print("❌ No adjacent enemies to push!")
                return False
        
        # Scholar: Create temporary shield (1 turn protection)
        elif piece.type == PieceType.SCHOLAR:
            piece.has_shield = True
            piece.shield_turns_remaining = 1
            print(f"🛡️ POWER ZONE ABILITY! Scholar creates a protective shield!")
            self.actions_remaining -= 1
            return True
        
        else:
            print(f"❌ {piece.type.name} has no special Power Zone ability!")
            return False
    
    def update_shields(self):
        """Update shield durations at turn start"""
        for piece in self.board.pieces:
            if piece.alive and piece.shield_turns_remaining > 0:
                piece.shield_turns_remaining -= 1
                if piece.shield_turns_remaining <= 0:
                    piece.has_shield = False
                    print(f"🛡️ {piece.player.name} {piece.type.name}'s shield expired!")
    
    def update_paradox_effects(self):
        """Update Paradox Zone effect durations"""
        for piece in self.board.pieces:
            if not piece.alive:
                continue
            
            # Update frozen effect
            if piece.frozen_turns_remaining > 0:
                piece.frozen_turns_remaining -= 1
                if piece.frozen_turns_remaining <= 0:
                    piece.is_frozen = False
                    print(f"❄️ {piece.player.name} {piece.type.name} can move again!")
            
            # Update double move effect
            if piece.double_move_turns_remaining > 0:
                piece.double_move_turns_remaining -= 1
                if piece.double_move_turns_remaining <= 0:
                    piece.has_double_move = False
                    print(f"⚡ {piece.player.name} {piece.type.name}'s double move expired!")
    
    def apply_paradox_effect(self, piece: Piece, position: Position):
        """Apply Paradox Zone effect when piece enters/is on the zone"""
        import random
        
        zone = self.board.get_zone_type(position)
        if zone != ZoneType.PARADOX:
            return
        
        effect = self.board.get_paradox_effect(position)
        if not effect:
            return
        
        print(f"\n🌀 PARADOX ZONE ACTIVATED!")
        print(f"Effect: {effect.value}")
        
        if effect == ParadoxEffect.TELEPORT:
            # Teleport to random empty position
            empty_positions = []
            for row in range(self.board.size):
                for col in range(self.board.size):
                    pos = Position(row, col)
                    if not self.board.get_piece_at(pos):
                        empty_positions.append(pos)
            
            if empty_positions:
                new_pos = random.choice(empty_positions)
                old_pos = piece.position
                self.board.move_piece(piece, new_pos)
                print(f"✨ {piece.player.name} {piece.type.name} teleported from {old_pos} to {new_pos}!")
        
        elif effect == ParadoxEffect.STRENGTH_REVERSE:
            # Reverse strength (weak becomes strong, strong becomes weak)
            # Calculate max possible strength
            max_strength = 20 if piece.is_merged else 10
            piece.strength = max_strength - piece.strength
            piece.strength_reversed = True
            print(f"🔄 {piece.player.name} {piece.type.name}'s strength reversed to {piece.strength}!")
        
        elif effect == ParadoxEffect.MOVEMENT_FREEZE:
            # Freeze movement for 1 turn
            piece.is_frozen = True
            piece.frozen_turns_remaining = 1
            print(f"❄️ {piece.player.name} {piece.type.name} is frozen! Cannot move for 1 turn!")
        
        elif effect == ParadoxEffect.DOUBLE_MOVE:
            # Grant double movement for 1 turn
            piece.has_double_move = True
            piece.double_move_turns_remaining = 1
            print(f"⚡ {piece.player.name} {piece.type.name} gains DOUBLE MOVE for 1 turn!")
    
    def make_move(self, target_position: Position) -> bool:
        """Make a move if valid"""
        if not self.selected_piece or target_position not in self.valid_moves:
            return False
        
        if self.actions_remaining <= 0:
            print("❌ No actions remaining!")
            return False
        
        # Check if piece is frozen
        if self.selected_piece.is_frozen:
            print(f"❄️ {self.selected_piece.type.name} is frozen and cannot move!")
            return False
        
        # Check for combat
        target_piece = self.board.get_piece_at(target_position)
        if target_piece:
            # This is an attack - reset no combat counter
            self.turns_without_combat = 0
            self.perform_attack(self.selected_piece, target_piece)
        else:
            # Regular move - increment no combat counter
            self.turns_without_movement = 0  # Movement happened
            
            old_pos = Position(self.selected_piece.position.row, self.selected_piece.position.col)
            self.board.move_piece(self.selected_piece, target_position)
            
            # Apply Paradox Zone effect if landed on one
            zone = self.board.get_zone_type(target_position)
            if zone == ZoneType.PARADOX:
                self.apply_paradox_effect(self.selected_piece, target_position)
            
            # Record move
            self.move_history.append({
                'piece': self.selected_piece.type.name,
                'from': old_pos,
                'to': target_position,
                'player': self.current_player.name
            })
            
            self.actions_remaining -= 1
        
        # Clear selection
        self.selected_piece = None
        self.valid_moves = []
        self.available_actions = []
        
        # Auto-switch if no actions left
        if self.actions_remaining <= 0:
            self.switch_player()
        
        return True
    
    def resolve_combat(self, attacker: Piece, defender: Piece):
        """Resolve combat between two pieces using Fuzzy Logic"""
        # Check if defender has shield
        if defender.has_shield:
            print(f"\n🛡️ SHIELD ACTIVE!")
            print(f"{defender.player.name} {defender.type.name} is protected by a shield!")
            print(f"⚔️ Attack blocked! Shield consumed.")
            defender.has_shield = False
            defender.shield_turns_remaining = 0
            return defender  # Defender protected, attacker's attack fails
        
        # Calculate final strengths
        attacker_strength = self.calculate_combat_strength(attacker)
        defender_strength = self.calculate_combat_strength(defender)
        
        print(f"\n⚔️ COMBAT!")
        print(f"{attacker.player.name} {attacker.type.name} (Str: {attacker_strength:.1f}) VS {defender.player.name} {defender.type.name} (Str: {defender_strength:.1f})")
        
        # Determine winner
        if attacker_strength > defender_strength:
            defender.alive = False
            print(f"✅ {attacker.player.name} {attacker.type.name} WINS!")
            return attacker
        elif defender_strength > attacker_strength:
            attacker.alive = False
            print(f"✅ {defender.player.name} {defender.type.name} DEFENDS!")
            return defender
        else:
            # Equal strength - both die
            attacker.alive = False
            defender.alive = False
            print(f"💥 MUTUAL DESTRUCTION!")
            return None
    
    def switch_player(self):
        """Switch to next player"""
        self.current_player = Player.RED if self.current_player == Player.BLUE else Player.BLUE
        if self.current_player == Player.BLUE:
            self.turn_number += 1
            # Randomize Paradox Zone effects at start of each round
            self.board.randomize_paradox_effects()
            print("\n🌀 PARADOX ZONES SHIFTED! Effects randomized!")
            
            # Increment stalemate counters
            self.turns_without_combat += 1
            self.turns_without_movement += 1
            
        self.actions_remaining = 2  # Reset actions for new turn
        self.update_shields()  # Update shield durations
        self.update_paradox_effects()  # Update paradox effect durations
    
    def perform_merge(self, piece: Piece) -> bool:
        """Merge piece with adjacent same-type ally"""
        if self.actions_remaining <= 0:
            return False
        
        allies = self.get_adjacent_allies(piece)
        for ally in allies:
            if ally.type == piece.type and not ally.is_merged and not piece.is_merged:
                # Merge!
                piece.strength = piece.base_strength * 2 + 2  # Debater(5) + Debater(5) = 12
                piece.is_merged = True
                piece.merge_count = 2
                piece.move_range += 1  # +1 movement range bonus!
                ally.alive = False  # Remove the merged piece
                
                print(f"🔗 MERGE! {piece.type.name} + {piece.type.name} = Super {piece.type.name}")
                print(f"   Strength: {piece.strength} | Movement Range: {piece.move_range} (+1 bonus)")
                
                self.actions_remaining -= 1
                return True
        
        return False
    
    def perform_split(self, piece: Piece) -> bool:
        """Split a merged piece back into two pieces"""
        if self.actions_remaining <= 0 or not piece.is_merged:
            return False
        
        # Find empty adjacent position
        adjacent_positions = [
            Position(piece.position.row + dr, piece.position.col + dc)
            for dr, dc in [(0,1), (1,0), (0,-1), (-1,0)]
        ]
        
        for pos in adjacent_positions:
            if self.board.is_valid_position(pos) and not self.board.get_piece_at(pos):
                # Split! Each piece gets original strength / 2
                split_strength = piece.base_strength // 2
                
                piece.strength = split_strength
                piece.is_merged = False
                piece.merge_count = 1
                piece.move_range -= 1  # Remove movement bonus
                
                # Create new piece at adjacent position with half strength
                new_piece = Piece(piece.type, piece.player, pos)
                new_piece.strength = split_strength
                new_piece.base_strength = split_strength
                self.board.pieces.append(new_piece)
                
                print(f"✂️ SPLIT! Super {piece.type.name} → {piece.type.name}({split_strength}) + {piece.type.name}({split_strength})")
                print(f"   Board control increased! More flexible positioning.")
                
                self.actions_remaining -= 1
                return True
        
        print("❌ No space to split!")
        return False
    
    def perform_attack(self, attacker: Piece, defender: Piece) -> bool:
        """Perform attack action"""
        if self.actions_remaining <= 0:
            return False
        
        winner = self.resolve_combat(attacker, defender)
        
        if winner == attacker:
            # Attacker wins, move to defender's position
            self.board.move_piece(attacker, defender.position)
        
        self.actions_remaining -= 1
        self.check_victory()
        return True
    
    def check_victory(self):
        """Check all three victory conditions"""
        # 1. CHECKMATE: Master Philosopher defeated
        blue_master_alive = any(p.alive and p.player == Player.BLUE and p.type == PieceType.MASTER for p in self.board.pieces)
        red_master_alive = any(p.alive and p.player == Player.RED and p.type == PieceType.MASTER for p in self.board.pieces)
        
        if not blue_master_alive:
            self.game_over = True
            self.winner = Player.RED
            self.victory_type = "checkmate"
            print("\n👑 CHECKMATE! RED WINS!")
            print("🏆 Blue Master Philosopher has been defeated!")
            return
        elif not red_master_alive:
            self.game_over = True
            self.winner = Player.BLUE
            self.victory_type = "checkmate"
            print("\n👑 CHECKMATE! BLUE WINS!")
            print("🏆 Red Master Philosopher has been defeated!")
            return
        
        # 2. DOMINATION: After 20 turns, check piece count + territory control
        if self.turn_number >= self.max_turns_for_domination:
            self.check_domination_victory()
            if self.game_over:
                return
        
        # 3. Check for stalemate/draw conditions
        self.check_stalemate()
    
    def check_domination_victory(self):
        """Check domination victory after max turns"""
        if self.game_over:
            return
        
        # Calculate domination score for each player
        blue_score = self.calculate_domination_score(Player.BLUE)
        red_score = self.calculate_domination_score(Player.RED)
        
        print(f"\n📊 DOMINATION EVALUATION (Turn {self.turn_number}):")
        print(f"   BLUE Score: {blue_score}")
        print(f"   RED Score: {red_score}")
        
        # Determine winner by domination
        if blue_score > red_score:
            self.game_over = True
            self.winner = Player.BLUE
            self.victory_type = "domination"
            print("\n🌟 DOMINATION! BLUE WINS!")
            print(f"🏆 Blue has superior pieces and territory control!")
        elif red_score > blue_score:
            self.game_over = True
            self.winner = Player.RED
            self.victory_type = "domination"
            print("\n🌟 DOMINATION! RED WINS!")
            print(f"🏆 Red has superior pieces and territory control!")
        else:
            # Equal scores = Draw
            self.game_over = True
            self.winner = None
            self.victory_type = "draw"
            print("\n🤝 DRAW! Equal domination scores!")
    
    def calculate_domination_score(self, player: Player) -> int:
        """Calculate domination score based on pieces and territory"""
        score = 0
        
        # Piece values
        piece_values = {
            PieceType.MASTER: 100,
            PieceType.LOGICIAN: 70,
            PieceType.DEBATER: 50,
            PieceType.SCHOLAR: 40
        }
        
        player_pieces = [p for p in self.board.pieces if p.alive and p.player == player]
        
        # 1. Piece count and strength
        for piece in player_pieces:
            score += piece_values[piece.type]
            score += piece.strength * 5  # Current strength matters
            
            # Bonus for merged pieces
            if piece.is_merged:
                score += 20
        
        # 2. Territory control (zone occupancy)
        for piece in player_pieces:
            zone = self.board.get_zone_type(piece.position)
            if zone == ZoneType.POWER:
                score += 30  # Controlling power zones is valuable
            elif zone == ZoneType.PARADOX:
                score += 15  # Paradox zones have strategic value
            
            # Center control bonus
            center_distance = abs(piece.position.row - 4.5) + abs(piece.position.col - 4.5)
            score += int((10 - center_distance) * 2)  # Closer to center = better
        
        # 3. Board coverage (number of controlled squares)
        controlled_squares = set()
        for piece in player_pieces:
            # Add piece's current position
            controlled_squares.add((piece.position.row, piece.position.col))
            # Add threatened squares
            valid_moves = self.get_valid_moves(piece)
            for move in valid_moves:
                controlled_squares.add((move.row, move.col))
        
        score += len(controlled_squares) * 3
        
        return score
    
    def check_resignation(self, ai_player, current_eval: float):
        """Check if AI should resign due to hopeless position"""
        if self.game_over:
            return
        
        # If AI evaluation is extremely negative, consider resignation
        if current_eval < self.resignation_threshold:
            # Double-check: is position truly hopeless?
            player_pieces = [p for p in self.board.pieces if p.alive and p.player == ai_player.player]
            enemy_pieces = [p for p in self.board.pieces if p.alive and p.player != ai_player.player]
            
            # Resign if:
            # 1. Massive piece disadvantage (enemy has 3x more pieces)
            # 2. OR evaluation is catastrophically bad
            if len(enemy_pieces) >= len(player_pieces) * 3 or current_eval < -800:
                self.game_over = True
                self.winner = Player.RED if ai_player.player == Player.BLUE else Player.BLUE
                self.victory_type = "resignation"
                print(f"\n🏳️ RESIGNATION! {ai_player.player.name} AI resigns!")
                print(f"🏆 {self.winner.name} WINS! Position deemed hopeless.")
                return True
        
        return False
    
    def get_board_state_hash(self) -> str:
        """Get a hash of current board state for repetition detection"""
        state = []
        for piece in sorted(self.board.pieces, key=lambda p: (p.position.row, p.position.col)):
            if piece.alive:
                state.append(f"{piece.player.name}{piece.type.name}{piece.position.row}{piece.position.col}{piece.strength}")
        return ''.join(state)
    
    def check_stalemate(self):
        """Check for stalemate conditions"""
        if self.game_over:
            return
        
        # Check for draw by repetition (same position 3 times)
        current_state = self.get_board_state_hash()
        self.position_history.append(current_state)
        
        # Keep only last 20 positions
        if len(self.position_history) > 20:
            self.position_history.pop(0)
        
        # Count repetitions of current state
        repetitions = self.position_history.count(current_state)
        if repetitions >= 3:
            self.game_over = True
            self.winner = None  # Draw
            print("\n🤝 DRAW! Position repeated 3 times (Stalemate by repetition)")
            return
        
        # Check for no progress (no combat or movement for too long)
        if self.turns_without_combat >= self.max_turns_without_progress:
            self.game_over = True
            self.winner = None  # Draw
            print(f"\n🤝 DRAW! No combat for {self.max_turns_without_progress} turns (Stalemate)")
            return
        
        # Check if both players only have scholars in corners (defensive stalemate)
        blue_pieces = [p for p in self.board.pieces if p.alive and p.player == Player.BLUE]
        red_pieces = [p for p in self.board.pieces if p.alive and p.player == Player.RED]
        
        blue_only_scholars = all(p.type == PieceType.SCHOLAR for p in blue_pieces)
        red_only_scholars = all(p.type == PieceType.SCHOLAR for p in red_pieces)
        
        if blue_only_scholars and red_only_scholars and len(blue_pieces) <= 2 and len(red_pieces) <= 2:
            # Both sides only have scholars, likely stuck in corners
            self.game_over = True
            self.winner = None
            print("\n🤝 DRAW! Both sides in defensive positions (Insufficient material)")
            return

# ==================== RENDERER ====================
class Renderer:
    """Handles all game rendering with enhanced visual effects"""
    
    def __init__(self, screen):
        self.screen = screen
        self.font_large = pygame.font.Font(None, 56)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 26)
        self.font_tiny = pygame.font.Font(None, 20)
        self.font_emoji = pygame.font.Font(None, 42)  # Larger font for emojis
        
        # Animation variables
        self.glow_phase = 0
        self.pulse_phase = 0
        
        # Create surfaces for glow effects
        self.glow_surface = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        self.board_surface = pygame.Surface((CELL_SIZE * BOARD_SIZE, CELL_SIZE * BOARD_SIZE), pygame.SRCALPHA)
    
    def draw_gradient_background(self):
        """Draw beautiful gradient background"""
        for y in range(SCREEN_HEIGHT):
            progress = y / SCREEN_HEIGHT
            r = int(COLOR_BG[0] + (COLOR_BG_GRADIENT[0] - COLOR_BG[0]) * progress)
            g = int(COLOR_BG[1] + (COLOR_BG_GRADIENT[1] - COLOR_BG[1]) * progress)
            b = int(COLOR_BG[2] + (COLOR_BG_GRADIENT[2] - COLOR_BG[2]) * progress)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (SCREEN_WIDTH, y))
    
    def draw_board(self, board: Board, selected_piece: Optional[Piece], valid_moves: List[Position]):
        """Draw the enhanced game board with beautiful zones"""
        
        # Update animation
        self.glow_phase = (self.glow_phase + GLOW_PULSE_SPEED) % (2 * math.pi)
        self.pulse_phase = (self.pulse_phase + 0.03) % (2 * math.pi)
        
        # Draw board border with glow effect
        border_rect = pygame.Rect(
            BOARD_OFFSET_X - 8, 
            BOARD_OFFSET_Y - 8,
            BOARD_SIZE * CELL_SIZE + 16,
            BOARD_SIZE * CELL_SIZE + 16
        )
        
        # Outer glow
        glow_intensity = int(30 + 20 * math.sin(self.glow_phase))
        for i in range(3):
            glow_color = (
                min(255, COLOR_GRID_GLOW[0] - i * 30),
                min(255, COLOR_GRID_GLOW[1] - i * 30),
                min(255, COLOR_GRID_GLOW[2] - i * 30)
            )
            pygame.draw.rect(self.screen, glow_color, 
                           border_rect.inflate(i * 4, i * 4), 2)
        
        # Main border
        pygame.draw.rect(self.screen, COLOR_GRID_GLOW, border_rect, 4)
        
        # Draw each cell with enhanced visuals
        for row in range(board.size):
            for col in range(board.size):
                x = BOARD_OFFSET_X + col * CELL_SIZE
                y = BOARD_OFFSET_Y + row * CELL_SIZE
                
                zone_type = board.zones[row][col]
                
                # Checkerboard pattern for normal cells
                if zone_type == ZoneType.NORMAL:
                    if (row + col) % 2 == 0:
                        color = COLOR_NORMAL_CELL
                    else:
                        color = COLOR_NORMAL_CELL_ALT
                    
                    # Draw cell
                    pygame.draw.rect(self.screen, color, (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.rect(self.screen, COLOR_GRID, (x, y, CELL_SIZE, CELL_SIZE), 1)
                
                # Power zones with golden glow
                elif zone_type == ZoneType.POWER:
                    pulse = math.sin(self.pulse_phase + (row + col) * 0.5) * 0.3 + 0.7
                    
                    # Glow effect
                    glow_surf = pygame.Surface((CELL_SIZE + 20, CELL_SIZE + 20), pygame.SRCALPHA)
                    glow_color = (*COLOR_POWER_ZONE_GLOW, int(60 * pulse))
                    pygame.draw.circle(glow_surf, glow_color, 
                                     (CELL_SIZE // 2 + 10, CELL_SIZE // 2 + 10), 
                                     CELL_SIZE // 2 + 10)
                    self.screen.blit(glow_surf, (x - 10, y - 10))
                    
                    # Main cell
                    base_color = tuple(int(c * pulse) for c in COLOR_POWER_ZONE)
                    pygame.draw.rect(self.screen, base_color, (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.rect(self.screen, COLOR_POWER_ZONE_GLOW, (x, y, CELL_SIZE, CELL_SIZE), 2)
                    
                    # Draw power symbol
                    symbol_size = 12
                    center_x, center_y = x + CELL_SIZE // 2, y + CELL_SIZE // 2
                    points = []
                    for i in range(8):
                        angle = i * math.pi / 4 + self.pulse_phase
                        px = center_x + math.cos(angle) * symbol_size
                        py = center_y + math.sin(angle) * symbol_size
                        points.append((px, py))
                    if len(points) > 2:
                        pygame.draw.polygon(self.screen, COLOR_POWER_ZONE_GLOW, points, 1)
                
                # Paradox zones with mystical purple effect
                elif zone_type == ZoneType.PARADOX:
                    pulse = math.sin(self.pulse_phase * 1.5 + (row + col) * 0.7) * 0.4 + 0.6
                    
                    # Animated glow
                    glow_surf = pygame.Surface((CELL_SIZE + 20, CELL_SIZE + 20), pygame.SRCALPHA)
                    glow_color = (*COLOR_PARADOX_ZONE_GLOW, int(80 * pulse))
                    pygame.draw.circle(glow_surf, glow_color, 
                                     (CELL_SIZE // 2 + 10, CELL_SIZE // 2 + 10), 
                                     CELL_SIZE // 2 + 10)
                    self.screen.blit(glow_surf, (x - 10, y - 10))
                    
                    # Main cell with gradient
                    base_color = tuple(int(c * pulse) for c in COLOR_PARADOX_ZONE)
                    pygame.draw.rect(self.screen, base_color, (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.rect(self.screen, COLOR_PARADOX_ZONE_GLOW, (x, y, CELL_SIZE, CELL_SIZE), 2)
                    
                    # Draw paradox symbol (infinity-like pattern)
                    center_x, center_y = x + CELL_SIZE // 2, y + CELL_SIZE // 2
                    for i in range(6):
                        angle = i * math.pi / 3 + self.pulse_phase * 2
                        radius = 10
                        px = center_x + math.cos(angle) * radius
                        py = center_y + math.sin(angle) * radius
                        pygame.draw.circle(self.screen, COLOR_PARADOX_ZONE_GLOW, (int(px), int(py)), 2)
                    
                    # Display current Paradox effect
                    effect = board.get_paradox_effect(Position(row, col))
                    if effect:
                        effect_symbols = {
                            ParadoxEffect.TELEPORT: "✨",
                            ParadoxEffect.STRENGTH_REVERSE: "🔄",
                            ParadoxEffect.MOVEMENT_FREEZE: "❄️",
                            ParadoxEffect.DOUBLE_MOVE: "⚡"
                        }
                        symbol = effect_symbols.get(effect, "?")
                        effect_text = self.font_small.render(symbol, True, COLOR_TEXT)
                        effect_rect = effect_text.get_rect(center=(center_x, center_y))
                        self.screen.blit(effect_text, effect_rect)
        
        # Highlight valid moves with animated effect
        for pos in valid_moves:
            x = BOARD_OFFSET_X + pos.col * CELL_SIZE
            y = BOARD_OFFSET_Y + pos.row * CELL_SIZE
            
            # Pulsing highlight
            pulse = math.sin(self.pulse_phase * 2) * 0.3 + 0.7
            highlight_alpha = int(150 * pulse)
            
            # Draw highlight surface
            highlight_surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            highlight_surf.fill((*COLOR_HIGHLIGHT, highlight_alpha))
            self.screen.blit(highlight_surf, (x, y))
            
            # Border
            pygame.draw.rect(self.screen, COLOR_HIGHLIGHT_GLOW, (x, y, CELL_SIZE, CELL_SIZE), 3)
            
            # Corner markers
            corner_size = 8
            pygame.draw.line(self.screen, COLOR_HIGHLIGHT_GLOW, (x, y), (x + corner_size, y), 3)
            pygame.draw.line(self.screen, COLOR_HIGHLIGHT_GLOW, (x, y), (x, y + corner_size), 3)
        
        # Highlight selected piece with special effect
        if selected_piece:
            x = BOARD_OFFSET_X + selected_piece.position.col * CELL_SIZE
            y = BOARD_OFFSET_Y + selected_piece.position.row * CELL_SIZE
            
            # Rotating selection indicator
            pulse = math.sin(self.pulse_phase * 3) * 0.4 + 0.6
            
            # Glow effect
            glow_surf = pygame.Surface((CELL_SIZE + 30, CELL_SIZE + 30), pygame.SRCALPHA)
            glow_color = (*COLOR_HIGHLIGHT_GLOW, int(100 * pulse))
            pygame.draw.circle(glow_surf, glow_color, 
                             (CELL_SIZE // 2 + 15, CELL_SIZE // 2 + 15), 
                             CELL_SIZE // 2 + 15)
            self.screen.blit(glow_surf, (x - 15, y - 15))
            
            # Animated border
            pygame.draw.rect(self.screen, COLOR_HIGHLIGHT_GLOW, (x, y, CELL_SIZE, CELL_SIZE), 4)
            
            # Corner decorations
            corner_size = 12
            offset = 4
            # Top-left
            pygame.draw.line(self.screen, (255, 255, 255), (x - offset, y - offset), 
                           (x + corner_size, y - offset), 3)
            pygame.draw.line(self.screen, (255, 255, 255), (x - offset, y - offset), 
                           (x - offset, y + corner_size), 3)
    
    def draw_pieces(self, board: Board):
        """Draw all pieces with enhanced visuals"""
        for piece in board.pieces:
            if not piece.alive:
                continue
            
            x = BOARD_OFFSET_X + piece.position.col * CELL_SIZE + CELL_SIZE // 2
            y = BOARD_OFFSET_Y + piece.position.row * CELL_SIZE + CELL_SIZE // 2
            
            # Get piece colors
            piece_color = piece.get_color()
            glow_color = COLOR_BLUE_GLOW if piece.player == Player.BLUE else COLOR_RED_GLOW
            
            # Piece glow effect
            glow_radius = CELL_SIZE // 3 + 8
            pulse = math.sin(self.pulse_phase + piece.position.row + piece.position.col) * 0.2 + 0.8
            
            for i in range(3):
                alpha = int(40 * pulse / (i + 1))
                glow_surf = pygame.Surface((glow_radius * 2 + 20, glow_radius * 2 + 20), pygame.SRCALPHA)
                glow_col = (*glow_color, alpha)
                pygame.draw.circle(glow_surf, glow_col, 
                                 (glow_radius + 10, glow_radius + 10), 
                                 glow_radius + i * 4)
                self.screen.blit(glow_surf, (x - glow_radius - 10, y - glow_radius - 10))
            
            # Main piece circle with gradient effect
            piece_radius = CELL_SIZE // 3
            
            # Outer ring
            pygame.draw.circle(self.screen, glow_color, (x, y), piece_radius + 4, 2)
            
            # Main circle
            pygame.draw.circle(self.screen, piece_color, (x, y), piece_radius)
            
            # Inner highlight
            highlight_offset = piece_radius // 3
            pygame.draw.circle(self.screen, (255, 255, 255, 100), 
                             (x - highlight_offset, y - highlight_offset), 
                             piece_radius // 4)
            
            # Border
            pygame.draw.circle(self.screen, COLOR_TEXT, (x, y), piece_radius, 2)
            
            # Draw piece symbol with shadow - Using larger emoji font
            symbol = piece.get_symbol()
            
            # Shadow
            shadow_text = self.font_emoji.render(symbol, True, COLOR_TEXT_SHADOW)
            shadow_rect = shadow_text.get_rect(center=(x + 2, y - 3))
            self.screen.blit(shadow_text, shadow_rect)
            
            # Main symbol
            symbol_text = self.font_emoji.render(symbol, True, COLOR_TEXT)
            symbol_rect = symbol_text.get_rect(center=(x, y - 5))
            self.screen.blit(symbol_text, symbol_rect)
            
            # Draw strength value with background
            strength_str = str(piece.strength)
            strength_bg_rect = pygame.Rect(0, 0, 28, 20)
            strength_bg_rect.center = (x, y + 18)
            
            # Strength background
            pygame.draw.rect(self.screen, piece_color, strength_bg_rect, border_radius=4)
            pygame.draw.rect(self.screen, glow_color, strength_bg_rect, 1, border_radius=4)
            
            # Strength text
            strength_text = self.font_small.render(strength_str, True, COLOR_TEXT)
            strength_rect = strength_text.get_rect(center=strength_bg_rect.center)
            self.screen.blit(strength_text, strength_rect)

            # --- Type Badge ---
            # Small accent circle with letter to identify piece type
            badge_radius = 10
            badge_x = x + piece_radius
            badge_y = y - piece_radius
            accent = piece.get_accent_color()

            # Badge background
            pygame.draw.circle(self.screen, accent, (badge_x, badge_y), badge_radius)
            pygame.draw.circle(self.screen, COLOR_TEXT, (badge_x, badge_y), badge_radius, 1)

            # Letter codes for quick recognition
            letters = {
                PieceType.MASTER: "M",
                PieceType.LOGICIAN: "L",
                PieceType.DEBATER: "D",
                PieceType.SCHOLAR: "S"
            }
            letter = letters[piece.type]
            letter_text = self.font_tiny.render(letter, True, (10, 10, 10))
            letter_rect = letter_text.get_rect(center=(badge_x, badge_y))
            self.screen.blit(letter_text, letter_rect)
            
            # --- Shield Indicator ---
            if piece.has_shield:
                shield_x = x - piece_radius
                shield_y = y - piece_radius
                # Draw shield icon
                shield_color = (100, 200, 255)
                shield_glow = (150, 230, 255)
                
                # Pulsing shield
                shield_pulse = math.sin(self.pulse_phase * 3) * 0.3 + 0.7
                
                # Shield glow
                glow_surf = pygame.Surface((30, 30), pygame.SRCALPHA)
                glow_col = (*shield_glow, int(120 * shield_pulse))
                pygame.draw.circle(glow_surf, glow_col, (15, 15), 12)
                self.screen.blit(glow_surf, (shield_x - 15, shield_y - 15))
                
                # Shield circle
                pygame.draw.circle(self.screen, shield_color, (shield_x, shield_y), 10)
                pygame.draw.circle(self.screen, shield_glow, (shield_x, shield_y), 10, 2)
                
                # Shield symbol
                shield_text = self.font_tiny.render("🛡️", True, COLOR_TEXT)
                shield_rect = shield_text.get_rect(center=(shield_x, shield_y - 2))
                self.screen.blit(shield_text, shield_rect)
            
            # --- Frozen Indicator ---
            if piece.is_frozen:
                freeze_x = x + piece_radius
                freeze_y = y + piece_radius
                # Draw freeze icon
                freeze_color = (150, 220, 255)
                freeze_glow = (200, 240, 255)
                
                # Pulsing freeze
                freeze_pulse = math.sin(self.pulse_phase * 3) * 0.3 + 0.7
                
                # Freeze glow
                glow_surf = pygame.Surface((30, 30), pygame.SRCALPHA)
                glow_col = (*freeze_glow, int(100 * freeze_pulse))
                pygame.draw.circle(glow_surf, glow_col, (15, 15), 12)
                self.screen.blit(glow_surf, (freeze_x - 15, freeze_y - 15))
                
                # Freeze circle
                pygame.draw.circle(self.screen, freeze_color, (freeze_x, freeze_y), 10)
                pygame.draw.circle(self.screen, freeze_glow, (freeze_x, freeze_y), 10, 2)
                
                # Freeze symbol
                freeze_text = self.font_tiny.render("❄️", True, COLOR_TEXT)
                freeze_rect = freeze_text.get_rect(center=(freeze_x, freeze_y - 2))
                self.screen.blit(freeze_text, freeze_rect)
            
            # --- Double Move Indicator ---
            if piece.has_double_move:
                double_x = x - piece_radius
                double_y = y + piece_radius
                # Draw double move icon
                double_color = (255, 220, 100)
                double_glow = (255, 240, 150)
                
                # Pulsing effect
                double_pulse = math.sin(self.pulse_phase * 4) * 0.3 + 0.7
                
                # Glow
                glow_surf = pygame.Surface((30, 30), pygame.SRCALPHA)
                glow_col = (*double_glow, int(120 * double_pulse))
                pygame.draw.circle(glow_surf, glow_col, (15, 15), 12)
                self.screen.blit(glow_surf, (double_x - 15, double_y - 15))
                
                # Circle
                pygame.draw.circle(self.screen, double_color, (double_x, double_y), 10)
                pygame.draw.circle(self.screen, double_glow, (double_x, double_y), 10, 2)
                
                # Symbol
                double_text = self.font_tiny.render("⚡", True, (50, 50, 50))
                double_rect = double_text.get_rect(center=(double_x, double_y - 2))
                self.screen.blit(double_text, double_rect)
    
    def draw_ui(self, game_state: GameState):
        """Draw beautiful UI elements with panels"""
        
        # === TOP PANEL - Game Title and Turn Info ===
        title_panel = pygame.Rect(SCREEN_WIDTH // 2 - 300, 15, 600, 80)
        self.draw_panel(title_panel)
        
        # Game title with glow
        title_text = "⚔️ THE PHILOSOPHER'S DUEL ⚔️"
        title_shadow = self.font_large.render(title_text, True, COLOR_TEXT_SHADOW)
        title_surface = self.font_large.render(title_text, True, COLOR_GRID_GLOW)
        title_rect = title_surface.get_rect(center=(SCREEN_WIDTH // 2, 35))
        self.screen.blit(title_shadow, title_rect.move(2, 2))
        self.screen.blit(title_surface, title_rect)
        
        # Turn info with AI indicator
        if game_state.ai_mode:
            turn_info = f"Turn: {game_state.turn_number}/{game_state.max_turns_for_domination} | Actions: {game_state.actions_remaining}/2 | AI vs AI 🤖"
        else:
            turn_info = f"Turn: {game_state.turn_number}/{game_state.max_turns_for_domination} | Actions: {game_state.actions_remaining}/2"
        turn_surface = self.font_small.render(turn_info, True, COLOR_TEXT)
        turn_rect = turn_surface.get_rect(center=(SCREEN_WIDTH // 2, 70))
        self.screen.blit(turn_surface, turn_rect)
        
        # === SELECTED PIECE INFO (Top Right) ===
        if game_state.selected_piece:
            info_panel = pygame.Rect(SCREEN_WIDTH - 260, 15, 240, 150)
            self.draw_panel(info_panel)
            
            piece = game_state.selected_piece
            piece_color = COLOR_BLUE_GLOW if piece.player == Player.BLUE else COLOR_RED_GLOW
            
            # Title
            info_title = self.font_small.render("SELECTED PIECE", True, COLOR_TEXT)
            self.screen.blit(info_title, (SCREEN_WIDTH - 245, 25))
            
            # Piece type with emoji
            merge_indicator = " [MERGED]" if piece.is_merged else ""
            piece_name = f"{piece.get_symbol()} {piece.type.value}{merge_indicator}"
            name_surface = self.font_tiny.render(piece_name, True, piece_color)
            self.screen.blit(name_surface, (SCREEN_WIDTH - 245, 50))
            
            # Stats
            stats_text = f"Strength: {piece.strength} | Range: {piece.move_range}"
            stats_surface = self.font_tiny.render(stats_text, True, COLOR_TEXT)
            self.screen.blit(stats_surface, (SCREEN_WIDTH - 245, 70))
            
            # Merge/Split benefits info
            if piece.is_merged:
                benefit = "✨ +1 Range | High Power"
                drawback = "⚠️ Less Flexible"
                benefit_surf = self.font_tiny.render(benefit, True, (100, 255, 100))
                drawback_surf = self.font_tiny.render(drawback, True, (255, 200, 100))
                self.screen.blit(benefit_surf, (SCREEN_WIDTH - 245, 90))
                self.screen.blit(drawback_surf, (SCREEN_WIDTH - 245, 108))
            
            # Movement info
            move_info = {
                PieceType.MASTER: "8 Directions × 1 cell",
                PieceType.LOGICIAN: "Diagonal+Forward × 1",
                PieceType.DEBATER: "All Directions × 2",
                PieceType.SCHOLAR: "H+V Only × 2"
            }
            move_surface = self.font_tiny.render(move_info[piece.type], True, COLOR_HIGHLIGHT)
            self.screen.blit(move_surface, (SCREEN_WIDTH - 245, 88 if not piece.is_merged else 128))
            
            # Zone info and special abilities
            zone = game_state.board.get_zone_type(piece.position)
            y_pos = 110 if not piece.is_merged else 148
            
            if zone == ZoneType.POWER:
                zone_text = "⚡ POWER ZONE!"
                zone_surf = self.font_tiny.render(zone_text, True, COLOR_POWER_ZONE_GLOW)
                self.screen.blit(zone_surf, (SCREEN_WIDTH - 245, y_pos))
                
                # Show special ability
                ability_text = ""
                if piece.type == PieceType.LOGICIAN:
                    ability_text = "↗️ Attack Range +1"
                elif piece.type == PieceType.DEBATER:
                    ability_text = "💨 Push Enemy"
                elif piece.type == PieceType.SCHOLAR:
                    if not piece.has_shield:
                        ability_text = "🛡️ Create Shield"
                    else:
                        ability_text = f"🛡️ Shielded ({piece.shield_turns_remaining}T)"
                
                if ability_text:
                    ability_surf = self.font_tiny.render(ability_text, True, (255, 255, 100))
                    self.screen.blit(ability_surf, (SCREEN_WIDTH - 245, y_pos + 18))
            
            # Available actions (only show in human mode)
            if game_state.available_actions and not game_state.ai_mode:
                actions_text = "Actions: " + ", ".join(game_state.available_actions)
                action_surface = self.font_tiny.render(actions_text, True, COLOR_POWER_ZONE_GLOW)
                action_y = y_pos + 36 if zone == ZoneType.POWER else y_pos
                self.screen.blit(action_surface, (SCREEN_WIDTH - 245, action_y))
        
        # === LEFT PANEL - Blue Player Info ===
        left_panel_x = BOARD_OFFSET_X - 150
        left_panel = pygame.Rect(left_panel_x, 110, 130, 650)
        self.draw_panel(left_panel)
        
        # Blue player header
        blue_header = self.font_medium.render("BLUE", True, COLOR_BLUE_GLOW)
        blue_rect = blue_header.get_rect(center=(left_panel_x + 65, 135))
        self.screen.blit(blue_header, blue_rect)
        
        # Blue piece count
        blue_pieces = [p for p in game_state.board.pieces if p.alive and p.player == Player.BLUE]
        blue_count = len(blue_pieces)
        
        count_text = self.font_small.render(f"Pieces: {blue_count}", True, COLOR_TEXT)
        self.screen.blit(count_text, (left_panel_x + 15, 165))
        
        # Blue piece breakdown
        y_offset = 200
        piece_types = {PieceType.MASTER: "👑", PieceType.LOGICIAN: "🧠", 
                      PieceType.DEBATER: "⚡", PieceType.SCHOLAR: "📚"}
        
        for ptype, symbol in piece_types.items():
            count = sum(1 for p in blue_pieces if p.type == ptype)
            if count > 0:
                piece_text = self.font_small.render(f"{symbol} × {count}", True, COLOR_BLUE_AI)
                self.screen.blit(piece_text, (left_panel_x + 20, y_offset))
                y_offset += 35
        
        # Current player indicator
        if game_state.current_player == Player.BLUE:
            indicator = self.font_medium.render("▶ ACTIVE", True, COLOR_BLUE_GLOW)
            pulse = math.sin(self.pulse_phase * 3) * 0.3 + 0.7
            glow_surf = pygame.Surface((120, 35), pygame.SRCALPHA)
            glow_surf.fill((*COLOR_BLUE_GLOW, int(50 * pulse)))
            self.screen.blit(glow_surf, (left_panel_x + 5, y_offset + 30))
            self.screen.blit(indicator, (left_panel_x + 8, y_offset + 30))
        
        # Blue Score (Bottom of panel)
        if not game_state.game_over:
            blue_score = game_state.calculate_domination_score(Player.BLUE)
            score_y = left_panel.bottom - 100
            
            # Score title
            score_title = self.font_small.render("SCORE", True, COLOR_BLUE_GLOW)
            score_title_rect = score_title.get_rect(center=(left_panel_x + 65, score_y))
            self.screen.blit(score_title, score_title_rect)
            
            # Score value with glow
            pulse = math.sin(self.pulse_phase * 2) * 0.2 + 0.8
            score_text = self.font_large.render(str(blue_score), True, COLOR_BLUE_AI)
            score_rect = score_text.get_rect(center=(left_panel_x + 65, score_y + 35))
            
            # Score glow
            glow_surf = pygame.Surface((80, 50), pygame.SRCALPHA)
            glow_color = (*COLOR_BLUE_GLOW, int(40 * pulse))
            pygame.draw.ellipse(glow_surf, glow_color, glow_surf.get_rect())
            self.screen.blit(glow_surf, (left_panel_x + 25, score_y + 10))
            self.screen.blit(score_text, score_rect)
        
        # === RIGHT PANEL - Red Player Info ===
        right_panel_x = BOARD_OFFSET_X + (BOARD_SIZE * CELL_SIZE) + 20
        right_panel = pygame.Rect(right_panel_x, 110, 130, 650)
        self.draw_panel(right_panel)
        
        # Red player header
        red_header = self.font_medium.render("RED", True, COLOR_RED_GLOW)
        red_rect = red_header.get_rect(center=(right_panel_x + 65, 135))
        self.screen.blit(red_header, red_rect)
        
        # Red piece count
        red_pieces = [p for p in game_state.board.pieces if p.alive and p.player == Player.RED]
        red_count = len(red_pieces)
        
        count_text = self.font_small.render(f"Pieces: {red_count}", True, COLOR_TEXT)
        self.screen.blit(count_text, (right_panel_x + 15, 165))
        
        # Red piece breakdown
        y_offset = 200
        for ptype, symbol in piece_types.items():
            count = sum(1 for p in red_pieces if p.type == ptype)
            if count > 0:
                piece_text = self.font_small.render(f"{symbol} × {count}", True, COLOR_RED_AI)
                self.screen.blit(piece_text, (right_panel_x + 20, y_offset))
                y_offset += 35
        
        # Current player indicator
        if game_state.current_player == Player.RED:
            indicator = self.font_medium.render("▶ ACTIVE", True, COLOR_RED_GLOW)
            pulse = math.sin(self.pulse_phase * 3) * 0.3 + 0.7
            glow_surf = pygame.Surface((120, 35), pygame.SRCALPHA)
            glow_surf.fill((*COLOR_RED_GLOW, int(50 * pulse)))
            self.screen.blit(glow_surf, (right_panel_x + 5, y_offset + 30))
            self.screen.blit(indicator, (right_panel_x + 8, y_offset + 30))
        
        # Red Score (Bottom of panel)
        if not game_state.game_over:
            red_score = game_state.calculate_domination_score(Player.RED)
            score_y = right_panel.bottom - 100
            
            # Score title
            score_title = self.font_small.render("SCORE", True, COLOR_RED_GLOW)
            score_title_rect = score_title.get_rect(center=(right_panel_x + 65, score_y))
            self.screen.blit(score_title, score_title_rect)
            
            # Score value with glow
            pulse = math.sin(self.pulse_phase * 2) * 0.2 + 0.8
            score_text = self.font_large.render(str(red_score), True, COLOR_RED_AI)
            score_rect = score_text.get_rect(center=(right_panel_x + 65, score_y + 35))
            
            # Score glow
            glow_surf = pygame.Surface((80, 50), pygame.SRCALPHA)
            glow_color = (*COLOR_RED_GLOW, int(40 * pulse))
            pygame.draw.ellipse(glow_surf, glow_color, glow_surf.get_rect())
            self.screen.blit(glow_surf, (right_panel_x + 25, score_y + 10))
            self.screen.blit(score_text, score_rect)
        
        # === GAME OVER SCREEN ===
        if game_state.game_over:
            # Dark overlay
            overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            self.screen.blit(overlay, (0, 0))
            
            # Victory panel
            victory_panel = pygame.Rect(SCREEN_WIDTH // 2 - 300, SCREEN_HEIGHT // 2 - 150, 600, 300)
            
            # Animated glow
            pulse = math.sin(self.pulse_phase * 2) * 0.3 + 0.7
            for i in range(5):
                glow_rect = victory_panel.inflate(i * 10, i * 10)
                glow_color = (*COLOR_GRID_GLOW, int(30 * pulse / (i + 1)))
                glow_surf = pygame.Surface((glow_rect.width, glow_rect.height), pygame.SRCALPHA)
                pygame.draw.rect(glow_surf, glow_color, glow_surf.get_rect(), border_radius=20)
                self.screen.blit(glow_surf, glow_rect.topleft)
            
            # Panel background
            pygame.draw.rect(self.screen, COLOR_PANEL_BG, victory_panel, border_radius=20)
            pygame.draw.rect(self.screen, COLOR_GRID_GLOW, victory_panel, 5, border_radius=20)
            
            # Winner or Draw text
            if game_state.winner:
                winner_color = COLOR_BLUE_GLOW if game_state.winner == Player.BLUE else COLOR_RED_GLOW
                winner_text = f"{game_state.winner.name} WINS!"
                
                # Shadow
                winner_shadow = self.font_large.render(winner_text, True, (0, 0, 0))
                shadow_rect = winner_shadow.get_rect(center=(SCREEN_WIDTH // 2 + 3, SCREEN_HEIGHT // 2 - 43))
                self.screen.blit(winner_shadow, shadow_rect)
                
                # Main text
                winner_surface = self.font_large.render(winner_text, True, winner_color)
                winner_rect = winner_surface.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 40))
                self.screen.blit(winner_surface, winner_rect)
                
                # Victory type message
                victory_messages = {
                    "checkmate": "👑 Checkmate! Master Defeated!",
                    "domination": "� Domination! Superior Control!",
                    "resignation": "🏳️ Resignation! Opponent Surrendered!"
                }
                victory_msg = victory_messages.get(game_state.victory_type, "�🏆 Victory Through Wisdom 🏆")
                msg_surface = self.font_medium.render(victory_msg, True, COLOR_TEXT)
                msg_rect = msg_surface.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20))
                self.screen.blit(msg_surface, msg_rect)
            else:
                # Draw message
                draw_text = "DRAW!"
                draw_color = COLOR_HIGHLIGHT_GLOW
                
                # Shadow
                draw_shadow = self.font_large.render(draw_text, True, (0, 0, 0))
                shadow_rect = draw_shadow.get_rect(center=(SCREEN_WIDTH // 2 + 3, SCREEN_HEIGHT // 2 - 43))
                self.screen.blit(draw_shadow, shadow_rect)
                
                # Main text
                draw_surface = self.font_large.render(draw_text, True, draw_color)
                draw_rect = draw_surface.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 40))
                self.screen.blit(draw_surface, draw_rect)
                
                # Draw message
                draw_msg = "🤝 The Philosophers Agree 🤝"
                msg_surface = self.font_medium.render(draw_msg, True, COLOR_TEXT)
                msg_rect = msg_surface.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20))
                self.screen.blit(msg_surface, msg_rect)
            
            # Restart instruction
            restart_text = "Press R to Restart"
            restart_surface = self.font_small.render(restart_text, True, COLOR_HIGHLIGHT)
            restart_rect = restart_surface.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 80))
            self.screen.blit(restart_surface, restart_rect)
    
    def draw_panel(self, rect: pygame.Rect):
        """Draw a beautiful panel with border and glow"""
        # Glow effect
        for i in range(3):
            glow_rect = rect.inflate(i * 6, i * 6)
            glow_alpha = 20 - i * 5
            glow_surf = pygame.Surface((glow_rect.width, glow_rect.height), pygame.SRCALPHA)
            pygame.draw.rect(glow_surf, (*COLOR_PANEL_BORDER, glow_alpha), 
                           glow_surf.get_rect(), border_radius=10)
            self.screen.blit(glow_surf, glow_rect.topleft)
        
        # Panel background
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, rect, border_radius=10)
        
        # Border
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, rect, 3, border_radius=10)
    
    def draw_piece_tooltip(self, piece: Piece, game_state: 'GameState'):
        """Draw detailed tooltip for hovered piece"""
        if not piece or not piece.alive:
            return
        
        # Get mouse position
        mouse_x, mouse_y = pygame.mouse.get_pos()
        
        # Tooltip dimensions
        tooltip_width = 200
        tooltip_height = 160
        padding = 10
        
        # Position tooltip near mouse (offset to avoid blocking cursor)
        tooltip_x = mouse_x + 15
        tooltip_y = mouse_y + 15
        
        # Keep tooltip on screen
        if tooltip_x + tooltip_width > SCREEN_WIDTH:
            tooltip_x = mouse_x - tooltip_width - 15
        if tooltip_y + tooltip_height > SCREEN_HEIGHT:
            tooltip_y = mouse_y - tooltip_height - 15
        
        # Create tooltip background with transparency
        tooltip_surface = pygame.Surface((tooltip_width, tooltip_height), pygame.SRCALPHA)
        
        # Background with glow
        pygame.draw.rect(tooltip_surface, (20, 25, 35, 240), 
                        (0, 0, tooltip_width, tooltip_height), border_radius=8)
        
        # Border color based on player
        border_color = COLOR_BLUE_AI if piece.player == Player.BLUE else COLOR_RED_AI
        pygame.draw.rect(tooltip_surface, border_color, 
                        (0, 0, tooltip_width, tooltip_height), 3, border_radius=8)
        
        # Title: Piece type and player
        piece_names = {
            PieceType.MASTER: "👑 Master",
            PieceType.LOGICIAN: "🧠 Logician", 
            PieceType.DEBATER: "⚡ Debater",
            PieceType.SCHOLAR: "📚 Scholar"
        }
        player_name = "BLUE" if piece.player == Player.BLUE else "RED"
        title = f"{piece_names[piece.type]}"
        title_surface = self.font_small.render(title, True, border_color)
        tooltip_surface.blit(title_surface, (padding, padding))
        
        # Player indicator
        player_surface = self.font_tiny.render(player_name, True, border_color)
        tooltip_surface.blit(player_surface, (tooltip_width - 50, padding))
        
        # Separator line
        y_pos = padding + 25
        pygame.draw.line(tooltip_surface, border_color, 
                        (padding, y_pos), (tooltip_width - padding, y_pos), 1)
        y_pos += 8
        
        # Strength info
        strength_text = f"Strength: {piece.strength}"
        if piece.is_merged:
            strength_text += " [MERGED]"
        strength_surface = self.font_tiny.render(strength_text, True, (220, 220, 220))
        tooltip_surface.blit(strength_surface, (padding, y_pos))
        y_pos += 22
        
        # Movement range
        move_text = f"Move Range: {piece.move_range}"
        move_surface = self.font_tiny.render(move_text, True, (220, 220, 220))
        tooltip_surface.blit(move_surface, (padding, y_pos))
        y_pos += 22
        
        # Zone info
        zone = game_state.board.get_zone_type(piece.position)
        zone_names = {
            ZoneType.NORMAL: "Normal",
            ZoneType.POWER: "⭐ Power Zone",
            ZoneType.PARADOX: "🌀 Paradox Zone"
        }
        zone_colors = {
            ZoneType.NORMAL: (180, 180, 180),
            ZoneType.POWER: COLOR_POWER_ZONE_GLOW,
            ZoneType.PARADOX: COLOR_PARADOX_ZONE_GLOW
        }
        zone_text = f"Zone: {zone_names[zone]}"
        zone_surface = self.font_tiny.render(zone_text, True, zone_colors[zone])
        tooltip_surface.blit(zone_surface, (padding, y_pos))
        y_pos += 22
        
        # Support count (adjacent allies)
        allies = game_state.get_adjacent_allies(piece)
        support_text = f"Support: {len(allies)} allies"
        support_surface = self.font_tiny.render(support_text, True, (100, 255, 100))
        tooltip_surface.blit(support_surface, (padding, y_pos))
        y_pos += 22
        
        # Threats count (adjacent enemies)
        enemies = game_state.get_adjacent_enemies(piece)
        threat_text = f"Threats: {len(enemies)} enemies"
        threat_color = (255, 100, 100) if len(enemies) > 0 else (150, 150, 150)
        threat_surface = self.font_tiny.render(threat_text, True, threat_color)
        tooltip_surface.blit(threat_surface, (padding, y_pos))
        y_pos += 22
        
        # Special status
        if piece.has_shield:
            shield_text = "🛡️ Shielded"
            shield_surface = self.font_tiny.render(shield_text, True, (100, 200, 255))
            tooltip_surface.blit(shield_surface, (padding, y_pos))
        
        # Blit tooltip to screen
        self.screen.blit(tooltip_surface, (tooltip_x, tooltip_y))

# ==================== MAIN GAME CLASS ====================
class PhilosophersDuel:
    """Main game class"""
    
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("The Philosopher's Duel - AI vs AI")
        self.clock = pygame.time.Clock()
        self.game_state = GameState(ai_mode=True)  # Enable AI mode
        self.renderer = Renderer(self.screen)
        self.running = True
        self.ai_thinking = False
        self.ai_delay = 1000  # 1 second delay between AI moves (milliseconds)
        self.last_ai_move_time = 0
        self.hovered_piece = None  # Track piece under cursor for tooltip
    
    def handle_events(self):
        """Handle pygame events"""
        # Update hovered piece based on mouse position
        mouse_x, mouse_y = pygame.mouse.get_pos()
        col = (mouse_x - BOARD_OFFSET_X) // CELL_SIZE
        row = (mouse_y - BOARD_OFFSET_Y) // CELL_SIZE
        
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            hover_pos = Position(row, col)
            self.hovered_piece = self.game_state.board.get_piece_at(hover_pos)
        else:
            self.hovered_piece = None
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN and not self.game_state.game_over and not self.game_state.ai_mode:
                # Only allow mouse input if not in AI mode
                mouse_x, mouse_y = pygame.mouse.get_pos()
                
                # Convert to board coordinates
                col = (mouse_x - BOARD_OFFSET_X) // CELL_SIZE
                row = (mouse_y - BOARD_OFFSET_Y) // CELL_SIZE
                
                if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
                    clicked_pos = Position(row, col)
                    
                    # If a piece is selected, try to move
                    if self.game_state.selected_piece:
                        if not self.game_state.make_move(clicked_pos):
                            # If move failed, try selecting new piece
                            self.game_state.select_piece(clicked_pos)
                    else:
                        # Select piece
                        self.game_state.select_piece(clicked_pos)
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    # Restart game
                    self.game_state = GameState(ai_mode=True)
                    self.last_ai_move_time = 0
                
                elif event.key == pygame.K_SPACE:
                    # Toggle AI mode
                    self.game_state.ai_mode = not self.game_state.ai_mode
                    print(f"🎮 AI Mode: {'ON' if self.game_state.ai_mode else 'OFF'}")
                
                elif event.key == pygame.K_e and not self.game_state.game_over and not self.game_state.ai_mode:
                    # End turn (skip remaining actions) - only in human mode
                    self.game_state.switch_player()
                
                # Special actions - only in human mode
                elif self.game_state.selected_piece and not self.game_state.game_over and not self.game_state.ai_mode:
                    if event.key == pygame.K_m and "merge" in self.game_state.available_actions:
                        # Merge action
                        if self.game_state.perform_merge(self.game_state.selected_piece):
                            self.game_state.selected_piece = None
                            self.game_state.valid_moves = []
                    
                    elif event.key == pygame.K_s and "split" in self.game_state.available_actions:
                        # Split action
                        if self.game_state.perform_split(self.game_state.selected_piece):
                            self.game_state.selected_piece = None
                            self.game_state.valid_moves = []
                    
                    elif event.key == pygame.K_a and "attack" in self.game_state.available_actions:
                        # Show attack targets
                        enemies = self.game_state.get_adjacent_enemies(self.game_state.selected_piece)
                        if enemies:
                            # Highlight enemy positions
                            self.game_state.valid_moves = [e.position for e in enemies]
    
    def update(self):
        """Update game logic"""
        # Update hovered piece every frame (for smooth tooltip)
        mouse_x, mouse_y = pygame.mouse.get_pos()
        col = (mouse_x - BOARD_OFFSET_X) // CELL_SIZE
        row = (mouse_y - BOARD_OFFSET_Y) // CELL_SIZE
        
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            hover_pos = Position(row, col)
            self.hovered_piece = self.game_state.board.get_piece_at(hover_pos)
        else:
            self.hovered_piece = None
        
        if self.game_state.game_over or not self.game_state.ai_mode:
            return
        
        # AI turn logic with delay
        current_time = pygame.time.get_ticks()
        
        if not self.ai_thinking and current_time - self.last_ai_move_time > self.ai_delay:
            self.ai_thinking = True
            
            # Get current AI
            if self.game_state.current_player == Player.BLUE:
                current_ai = self.game_state.blue_ai
            else:
                current_ai = self.game_state.red_ai
            
            # Get and execute best action
            action = current_ai.get_best_action(self.game_state)
            
            if action:
                current_ai.execute_action(self.game_state, action)
                # Turn is switched inside execute_action now
            else:
                # No valid action, end turn
                print(f"🤖 {self.game_state.current_player.name} AI: No valid actions, ending turn")
                self.game_state.switch_player()
            
            self.last_ai_move_time = current_time
            self.ai_thinking = False
    
    def render(self):
        """Render everything with beautiful effects"""
        # Draw gradient background
        self.renderer.draw_gradient_background()
        
        # Draw game elements
        self.renderer.draw_board(self.game_state.board, 
                                self.game_state.selected_piece, 
                                self.game_state.valid_moves)
        self.renderer.draw_pieces(self.game_state.board)
        self.renderer.draw_ui(self.game_state)
        
        # Draw tooltip for hovered piece (on top of everything)
        if self.hovered_piece:
            self.renderer.draw_piece_tooltip(self.hovered_piece, self.game_state)
        
        pygame.display.flip()
    
    def run(self):
        """Main game loop"""
        while self.running:
            self.handle_events()
            self.update()
            self.render()
            self.clock.tick(FPS)
        
        pygame.quit()

# ==================== ENTRY POINT ====================
if __name__ == "__main__":
    game = PhilosophersDuel()
    game.run()