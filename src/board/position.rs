//! Self-contained board state with bitboards, 64-byte mailbox, incremental Zobrist key, cached
//! checkers/pins, and in-place make/unmake.

use super::attacks::{
    between, bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks,
    rook_attacks,
};
use super::mv::Move;
use super::types::{Bitboard, CastlingRights, Color, Piece, Rank, Role, Square};
use super::zobrist_table::{castling_key, ep_file_key, piece_key, turn_key};

/// Saved state required to reverse a move or null move in O(1).
#[derive(Clone, Copy, Debug)]
pub struct UndoInfo {
    captured: Option<Role>,
    castling: CastlingRights,
    ep_square: Option<Square>,
    has_legal_ep: bool,
    halfmoves: u32,
    key: u64,
    checkers: Bitboard,
    pinned: Bitboard,
}

impl UndoInfo {
    /// Whether the position before the move had a legal en passant capture.
    #[inline(always)]
    pub const fn had_legal_ep(self) -> bool {
        self.has_legal_ep
    }

    /// Castling rights before the move.
    #[inline(always)]
    pub const fn castling(self) -> CastlingRights {
        self.castling
    }
}

/// Complete position for standard chess.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    by_color: [Bitboard; 2],
    by_role: [Bitboard; 6],
    mailbox: [Option<Piece>; 64],
    turn: Color,
    castling: CastlingRights,
    ep_square: Option<Square>,
    has_legal_ep: bool,
    halfmoves: u32,
    fullmoves: u32,
    key: u64,
    checkers: Bitboard,
    pinned: Bitboard,
}

impl Default for Position {
    fn default() -> Position {
        super::fen::position_from_fen(super::fen::START_FEN).expect("START_FEN is valid")
    }
}

impl Position {
    /// Build a `Position` from validated raw fields and compute its Zobrist key, legal en passant
    /// flag, checkers, and pinned pieces.
    pub(super) fn from_parts(
        mailbox: [Option<Piece>; 64],
        turn: Color,
        castling: CastlingRights,
        ep_square: Option<Square>,
        halfmoves: u32,
        fullmoves: u32,
    ) -> Position {
        let mut by_color = [Bitboard::EMPTY; 2];
        let mut by_role = [Bitboard::EMPTY; 6];
        for (idx, cell) in mailbox.iter().enumerate() {
            if let Some(piece) = *cell {
                let bb = Bitboard::from_square(Square::ALL[idx]);
                by_color[piece.color().index()] |= bb;
                by_role[piece.role().index()] |= bb;
            }
        }
        let mut pos = Position {
            by_color,
            by_role,
            mailbox,
            turn,
            castling,
            ep_square,
            has_legal_ep: false,
            halfmoves,
            fullmoves,
            key: 0,
            checkers: Bitboard::EMPTY,
            pinned: Bitboard::EMPTY,
        };
        pos.has_legal_ep = pos.compute_has_legal_ep();
        pos.key = pos.compute_key();
        pos.update_check_and_pins();
        pos
    }

    // ---- Queries ----

    #[inline(always)]
    pub const fn turn(&self) -> Color {
        self.turn
    }

    #[inline(always)]
    pub const fn occupied(&self) -> Bitboard {
        Bitboard(self.by_color[0].0 | self.by_color[1].0)
    }

    #[inline(always)]
    pub const fn by_color(&self, color: Color) -> Bitboard {
        self.by_color[color.index()]
    }

    #[inline(always)]
    pub const fn by_role(&self, role: Role) -> Bitboard {
        self.by_role[role.index()]
    }

    #[inline(always)]
    pub const fn by_piece(&self, piece: Piece) -> Bitboard {
        Bitboard(self.by_color[piece.color().index()].0 & self.by_role[piece.role().index()].0)
    }

    #[inline(always)]
    pub const fn our(&self, role: Role) -> Bitboard {
        Bitboard(self.by_color[self.turn.index()].0 & self.by_role[role.index()].0)
    }

    #[inline(always)]
    pub const fn them(&self) -> Bitboard {
        self.by_color[self.turn.other().index()]
    }

    #[inline(always)]
    pub const fn pawns(&self) -> Bitboard {
        self.by_role[Role::Pawn.index()]
    }

    #[inline(always)]
    pub const fn knights(&self) -> Bitboard {
        self.by_role[Role::Knight.index()]
    }

    #[inline(always)]
    pub const fn bishops(&self) -> Bitboard {
        self.by_role[Role::Bishop.index()]
    }

    #[inline(always)]
    pub const fn rooks(&self) -> Bitboard {
        self.by_role[Role::Rook.index()]
    }

    #[inline(always)]
    pub const fn queens(&self) -> Bitboard {
        self.by_role[Role::Queen.index()]
    }

    #[inline(always)]
    pub const fn kings(&self) -> Bitboard {
        self.by_role[Role::King.index()]
    }

    #[inline(always)]
    pub const fn bishops_and_queens(&self) -> Bitboard {
        Bitboard(self.by_role[Role::Bishop.index()].0 | self.by_role[Role::Queen.index()].0)
    }

    #[inline(always)]
    pub const fn rooks_and_queens(&self) -> Bitboard {
        Bitboard(self.by_role[Role::Rook.index()].0 | self.by_role[Role::Queen.index()].0)
    }

    #[inline(always)]
    pub const fn king_of(&self, color: Color) -> Option<Square> {
        Bitboard(self.by_color[color.index()].0 & self.by_role[Role::King.index()].0).first()
    }

    #[inline(always)]
    pub const fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index()]
    }

    #[inline(always)]
    pub const fn role_at(&self, sq: Square) -> Option<Role> {
        match self.mailbox[sq.index()] {
            Some(p) => Some(p.role()),
            None => None,
        }
    }

    /// Piece that moved in `m`, read from the pre-move board.
    #[inline(always)]
    pub const fn mover_role(&self, m: Move) -> Role {
        match self.mailbox[m.from().index()] {
            Some(p) => p.role(),
            None => panic!("move origin square is empty"),
        }
    }

    /// Role captured by `m`, read from the pre-move board.
    #[inline(always)]
    pub const fn captured_role(&self, m: Move) -> Option<Role> {
        if m.is_en_passant() {
            Some(Role::Pawn)
        } else if m.is_capture() {
            self.role_at(m.to())
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn castling(&self) -> CastlingRights {
        self.castling
    }

    #[inline(always)]
    pub const fn maybe_ep_square(&self) -> Option<Square> {
        self.ep_square
    }

    #[inline(always)]
    pub const fn has_legal_ep(&self) -> bool {
        self.has_legal_ep
    }

    #[inline(always)]
    pub const fn legal_ep_square(&self) -> Option<Square> {
        if self.has_legal_ep {
            self.ep_square
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn halfmoves(&self) -> u32 {
        self.halfmoves
    }

    #[inline(always)]
    pub const fn fullmoves(&self) -> u32 {
        self.fullmoves
    }

    #[inline(always)]
    pub const fn key(&self) -> u64 {
        self.key
    }

    #[inline(always)]
    pub const fn checkers(&self) -> Bitboard {
        self.checkers
    }

    #[inline(always)]
    pub const fn pinned(&self) -> Bitboard {
        self.pinned
    }

    #[inline(always)]
    pub const fn is_check(&self) -> bool {
        self.checkers.any()
    }

    #[inline(always)]
    pub const fn has_non_pawn_material(&self, color: Color) -> bool {
        let ours = self.by_color[color.index()].0;
        let pawns_and_king =
            self.by_role[Role::Pawn.index()].0 | self.by_role[Role::King.index()].0;
        (ours & !pawns_and_king) != 0
    }

    /// Standard chess draw by insufficient material (matches `shakmaty` rules).
    pub fn is_insufficient_material(&self) -> bool {
        if (self.pawns() | self.rooks() | self.queens()).any() {
            return false;
        }
        let minors = self.knights() | self.bishops();
        let minor_count = minors.count();
        if minor_count <= 1 {
            return true;
        }
        if self.knights().any() {
            return false;
        }
        // Only bishops (plus kings): insufficient when every bishop shares the same square color.
        let on_light = (self.bishops() & Bitboard::LIGHT_SQUARES).any();
        let on_dark = (self.bishops() & Bitboard::DARK_SQUARES).any();
        !(on_light && on_dark)
    }

    /// All pieces of `side` attacking `sq` with occupancy `occ`.
    #[inline]
    pub fn attacks_to(&self, sq: Square, side: Color, occ: Bitboard) -> Bitboard {
        let theirs = self.by_color(side);
        let mut att = Bitboard::EMPTY;
        att |= pawn_attacks(!side, sq) & self.pawns();
        att |= knight_attacks(sq) & self.knights();
        att |= king_attacks(sq) & self.kings();
        let bq = self.bishops_and_queens();
        if (bishop_attacks(sq, Bitboard::EMPTY) & bq & theirs).any() {
            att |= bishop_attacks(sq, occ) & bq;
        }
        let rq = self.rooks_and_queens();
        if (rook_attacks(sq, Bitboard::EMPTY) & rq & theirs).any() {
            att |= rook_attacks(sq, occ) & rq;
        }
        att & theirs
    }

    /// Fast boolean test: is `sq` attacked by any piece of `side` under occupancy `occ`?
    #[inline]
    pub fn is_attacked_by(&self, sq: Square, side: Color, occ: Bitboard) -> bool {
        let theirs = self.by_color(side);
        if (pawn_attacks(!side, sq) & self.pawns() & theirs).any() {
            return true;
        }
        if (knight_attacks(sq) & self.knights() & theirs).any() {
            return true;
        }
        if (king_attacks(sq) & self.kings() & theirs).any() {
            return true;
        }
        let bq = self.bishops_and_queens() & theirs;
        if bq.any() && (bishop_attacks(sq, occ) & bq).any() {
            return true;
        }
        let rq = self.rooks_and_queens() & theirs;
        rq.any() && (rook_attacks(sq, occ) & rq).any()
    }

    /// Recompute the Zobrist key from scratch.
    pub fn compute_key(&self) -> u64 {
        let mut key = 0u64;
        for color in Color::ALL {
            let c_bb = self.by_color(color);
            for role in Role::ALL {
                for sq in c_bb & self.by_role(role) {
                    key ^= piece_key(color, role, sq);
                }
            }
        }
        key ^= castling_key(self.castling);
        if self.has_legal_ep {
            if let Some(ep) = self.ep_square {
                key ^= ep_file_key(ep.file());
            }
        }
        if self.turn == Color::White {
            key ^= turn_key();
        }
        key
    }

    /// Whether the current `ep_square` has at least one legal en passant capture.
    fn compute_has_legal_ep(&self) -> bool {
        let Some(to) = self.ep_square else {
            return false;
        };
        let us = self.turn;
        let candidates = self.our(Role::Pawn) & pawn_attacks(!us, to);
        if candidates.is_empty() {
            return false;
        }
        let Some(king) = self.king_of(us) else {
            return false;
        };
        let occupied = self.occupied();
        for from in candidates {
            let captured = Square::from_coords(to.file(), from.rank());
            let after = occupied.toggled(from).toggled(captured).with(to);
            if (self.attacks_to(king, !us, after).without(captured)).is_empty() {
                return true;
            }
        }
        false
    }

    /// Recompute `checkers` and `pinned` for `self.turn`.
    #[inline]
    fn update_check_and_pins(&mut self) {
        let us = self.turn;
        let Some(king) = self.king_of(us) else {
            self.checkers = Bitboard::EMPTY;
            self.pinned = Bitboard::EMPTY;
            return;
        };
        let them = self.by_color(!us);
        let occupied = self.occupied();
        self.checkers = self.attacks_to(king, !us, occupied);

        let snipers = ((rook_attacks(king, Bitboard::EMPTY) & self.rooks_and_queens())
            | (bishop_attacks(king, Bitboard::EMPTY) & self.bishops_and_queens()))
            & them;
        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let between_bb = between(king, sniper) & occupied;
            if between_bb.any() && !between_bb.more_than_one() {
                pinned |= between_bb;
            }
        }
        self.pinned = pinned & self.by_color(us);
    }

    /// Whether playing the legal move `m` in this position gives check, without cloning or mutating.
    pub fn gives_check(&self, m: Move) -> bool {
        let us = self.turn;
        let Some(enemy_king) = self.king_of(!us) else {
            return false;
        };
        let from = m.from();
        let to = m.to();
        let left = Bitboard::from_square(from);
        let occupied = self.occupied();

        if let Some(side) = m.castle_side() {
            let rook_from = side.rook_from(us);
            let rook_to = side.rook_to(us);
            let after = (occupied ^ left ^ Bitboard::from_square(rook_from))
                | Bitboard::from_square(to)
                | Bitboard::from_square(rook_to);
            let straight =
                (self.by_color(us) & !Bitboard::from_square(rook_from) & self.rooks_and_queens())
                    | Bitboard::from_square(rook_to);
            return (rook_attacks(enemy_king, after) & straight).any();
        }

        if m.is_en_passant() {
            let captured = m.ep_captured_square();
            let after =
                (occupied ^ left ^ Bitboard::from_square(captured)) | Bitboard::from_square(to);
            if pawn_attacks(us, to).contains(enemy_king) {
                return true;
            }
            let ours = (self.by_color(us) & !left) | Bitboard::from_square(to);
            return (bishop_attacks(enemy_king, after) & ours & self.bishops_and_queens()).any()
                || (rook_attacks(enemy_king, after) & ours & self.rooks_and_queens()).any();
        }

        let moved_role = m.promotion().unwrap_or_else(|| self.mover_role(m));
        let after = (occupied ^ left) | Bitboard::from_square(to);

        let direct = match moved_role {
            Role::Pawn => pawn_attacks(us, to).contains(enemy_king),
            Role::Knight => knight_attacks(to).contains(enemy_king),
            Role::Bishop => bishop_attacks(to, after).contains(enemy_king),
            Role::Rook => rook_attacks(to, after).contains(enemy_king),
            Role::Queen => queen_attacks(to, after).contains(enemy_king),
            Role::King => false,
        };
        if direct {
            return true;
        }

        // Discovered check through `from`.
        let behind = self.by_color(us) & !left;
        if (bishop_attacks(enemy_king, Bitboard::EMPTY) & left).any()
            && (bishop_attacks(enemy_king, after) & behind & self.bishops_and_queens()).any()
        {
            return true;
        }
        if (rook_attacks(enemy_king, Bitboard::EMPTY) & left).any()
            && (rook_attacks(enemy_king, after) & behind & self.rooks_and_queens()).any()
        {
            return true;
        }
        false
    }

    // ---- Low-level piece mutation helpers ----

    #[inline(always)]
    fn put_piece(&mut self, color: Color, role: Role, sq: Square) {
        let bb = Bitboard::from_square(sq);
        self.by_color[color.index()] |= bb;
        self.by_role[role.index()] |= bb;
        self.mailbox[sq.index()] = Some(Piece::new(color, role));
    }

    #[inline(always)]
    fn remove_piece(&mut self, color: Color, role: Role, sq: Square) {
        let bb = Bitboard::from_square(sq);
        self.by_color[color.index()] ^= bb;
        self.by_role[role.index()] ^= bb;
        self.mailbox[sq.index()] = None;
    }

    #[inline(always)]
    fn move_piece(&mut self, color: Color, role: Role, from: Square, to: Square) {
        let toggle = Bitboard::from_square(from) | Bitboard::from_square(to);
        self.by_color[color.index()] ^= toggle;
        self.by_role[role.index()] ^= toggle;
        self.mailbox[from.index()] = None;
        self.mailbox[to.index()] = Some(Piece::new(color, role));
    }

    // ---- Make / Unmake ----

    /// Apply a legal move in place, returning the [`UndoInfo`] needed to reverse it.
    pub fn make_move(&mut self, m: Move) -> UndoInfo {
        let us = self.turn;
        let them = !us;
        let from = m.from();
        let to = m.to();
        let role = self.mover_role(m);
        let captured = self.captured_role(m);

        let undo = UndoInfo {
            captured,
            castling: self.castling,
            ep_square: self.ep_square,
            has_legal_ep: self.has_legal_ep,
            halfmoves: self.halfmoves,
            key: self.key,
            checkers: self.checkers,
            pinned: self.pinned,
        };

        let mut key = self.key ^ turn_key();
        if self.has_legal_ep {
            if let Some(ep) = self.ep_square {
                key ^= ep_file_key(ep.file());
            }
        }
        self.ep_square = None;
        self.has_legal_ep = false;

        if role == Role::Pawn || captured.is_some() {
            self.halfmoves = 0;
        } else {
            self.halfmoves += 1;
        }
        if us == Color::Black {
            self.fullmoves += 1;
        }

        if let Some(side) = m.castle_side() {
            let rook_from = side.rook_from(us);
            let rook_to = side.rook_to(us);
            self.move_piece(us, Role::King, from, to);
            self.move_piece(us, Role::Rook, rook_from, rook_to);
            key ^= piece_key(us, Role::King, from)
                ^ piece_key(us, Role::King, to)
                ^ piece_key(us, Role::Rook, rook_from)
                ^ piece_key(us, Role::Rook, rook_to);
        } else if m.is_en_passant() {
            let cap_sq = m.ep_captured_square();
            self.remove_piece(them, Role::Pawn, cap_sq);
            self.move_piece(us, Role::Pawn, from, to);
            key ^= piece_key(them, Role::Pawn, cap_sq)
                ^ piece_key(us, Role::Pawn, from)
                ^ piece_key(us, Role::Pawn, to);
        } else {
            if let Some(cap_role) = captured {
                self.remove_piece(them, cap_role, to);
                key ^= piece_key(them, cap_role, to);
            }
            if let Some(promo) = m.promotion() {
                self.remove_piece(us, Role::Pawn, from);
                self.put_piece(us, promo, to);
                key ^= piece_key(us, Role::Pawn, from) ^ piece_key(us, promo, to);
            } else {
                self.move_piece(us, role, from, to);
                key ^= piece_key(us, role, from) ^ piece_key(us, role, to);
            }
        }

        let old_castling = self.castling;
        if old_castling.any() {
            self.castling.update(from, to);
            if self.castling != old_castling {
                key ^= castling_key(old_castling) ^ castling_key(self.castling);
            }
        }

        self.turn = them;

        if m.is_double_pawn() {
            let skipped = Square::from_coords(
                from.file(),
                Rank::new(((from.rank() as u8) + (to.rank() as u8)) / 2),
            );
            self.ep_square = Some(skipped);
            if (pawn_attacks(us, skipped) & self.our(Role::Pawn)).any()
                && self.compute_has_legal_ep()
            {
                self.has_legal_ep = true;
                key ^= ep_file_key(skipped.file());
            }
        }

        self.key = key;
        self.update_check_and_pins();
        debug_assert_eq!(self.key, self.compute_key(), "incremental Zobrist mismatch");
        undo
    }

    /// Reverse a move applied by [`Position::make_move`].
    pub fn unmake_move(&mut self, m: Move, undo: UndoInfo) {
        let them = self.turn;
        let us = !them;
        let from = m.from();
        let to = m.to();

        self.turn = us;
        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.has_legal_ep = undo.has_legal_ep;
        self.halfmoves = undo.halfmoves;
        self.key = undo.key;
        self.checkers = undo.checkers;
        self.pinned = undo.pinned;
        if us == Color::Black {
            self.fullmoves -= 1;
        }

        if let Some(side) = m.castle_side() {
            self.move_piece(us, Role::King, to, from);
            self.move_piece(us, Role::Rook, side.rook_to(us), side.rook_from(us));
        } else if m.is_en_passant() {
            self.move_piece(us, Role::Pawn, to, from);
            self.put_piece(them, Role::Pawn, m.ep_captured_square());
        } else {
            if let Some(promo) = m.promotion() {
                self.remove_piece(us, promo, to);
                self.put_piece(us, Role::Pawn, from);
            } else {
                let role = self.mailbox[to.index()]
                    .expect("moved piece on target")
                    .role();
                self.move_piece(us, role, to, from);
            }
            if let Some(cap_role) = undo.captured {
                self.put_piece(them, cap_role, to);
            }
        }
    }

    /// Pass the turn (null move). Caller must ensure the side to move is not in check.
    pub fn make_null(&mut self) -> UndoInfo {
        debug_assert!(!self.is_check());
        let undo = UndoInfo {
            captured: None,
            castling: self.castling,
            ep_square: self.ep_square,
            has_legal_ep: self.has_legal_ep,
            halfmoves: self.halfmoves,
            key: self.key,
            checkers: self.checkers,
            pinned: self.pinned,
        };
        let mut key = self.key ^ turn_key();
        if self.has_legal_ep {
            if let Some(ep) = self.ep_square {
                key ^= ep_file_key(ep.file());
            }
        }
        self.ep_square = None;
        self.has_legal_ep = false;
        self.turn = !self.turn;
        self.key = key;
        self.update_check_and_pins();
        debug_assert_eq!(self.key, self.compute_key(), "null Zobrist mismatch");
        undo
    }

    /// Reverse a null move applied by [`Position::make_null`].
    pub fn unmake_null(&mut self, undo: UndoInfo) {
        self.turn = !self.turn;
        self.ep_square = undo.ep_square;
        self.has_legal_ep = undo.has_legal_ep;
        self.key = undo.key;
        self.checkers = undo.checkers;
        self.pinned = undo.pinned;
    }

    /// Precompute the child Zobrist key after `m` for TT prefetching before `make_move`.
    /// Falls back to exact double-push legality check without mutating or cloning `self`.
    #[inline]
    pub fn key_after_move(&self, m: Move) -> u64 {
        let us = self.turn;
        let them = !us;
        let from = m.from();
        let to = m.to();
        let role = self.mover_role(m);
        let mut key = self.key ^ turn_key();
        if self.has_legal_ep {
            if let Some(ep) = self.ep_square {
                key ^= ep_file_key(ep.file());
            }
        }
        if let Some(side) = m.castle_side() {
            let rook_from = side.rook_from(us);
            let rook_to = side.rook_to(us);
            key ^= piece_key(us, Role::King, from)
                ^ piece_key(us, Role::King, to)
                ^ piece_key(us, Role::Rook, rook_from)
                ^ piece_key(us, Role::Rook, rook_to);
        } else if m.is_en_passant() {
            let cap_sq = m.ep_captured_square();
            key ^= piece_key(them, Role::Pawn, cap_sq)
                ^ piece_key(us, Role::Pawn, from)
                ^ piece_key(us, Role::Pawn, to);
        } else {
            if let Some(cap_role) = self.captured_role(m) {
                key ^= piece_key(them, cap_role, to);
            }
            let added = m.promotion().unwrap_or(role);
            key ^= piece_key(us, role, from) ^ piece_key(us, added, to);
            if m.is_double_pawn() {
                let skipped = Square::from_coords(
                    from.file(),
                    Rank::new(((from.rank() as u8) + (to.rank() as u8)) / 2),
                );
                let candidates = self.by_color(them) & self.pawns() & pawn_attacks(us, skipped);
                if candidates.any() {
                    if let Some(enemy_king) = self.king_of(them) {
                        let base_occ = self.occupied().toggled(from).with(to);
                        for ep_from in candidates {
                            let ep_after = base_occ.toggled(to).with(skipped).toggled(ep_from);
                            if (self.attacks_to(enemy_king, us, ep_after).without(to)).is_empty() {
                                key ^= ep_file_key(skipped.file());
                                break;
                            }
                        }
                    }
                }
            }
        }
        let old_castling = self.castling;
        if old_castling.any() {
            let mut next_castling = old_castling;
            next_castling.update(from, to);
            if next_castling != old_castling {
                key ^= castling_key(old_castling) ^ castling_key(next_castling);
            }
        }
        key
    }
}
