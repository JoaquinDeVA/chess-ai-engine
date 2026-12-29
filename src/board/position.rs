//! Self-contained board state with bitboards, 64-byte mailbox, incremental Zobrist key, cached
//! checkers/pins, and in-place make/unmake.

use super::attacks::{
    aligned, between, bishop_attacks, bishop_rays, king_attacks, knight_attacks, pawn_attacks,
    queen_attacks, rook_attacks, rook_rays,
};
use super::mv::Move;
use super::types::{Bitboard, CastlingRights, CastlingSide, Color, Piece, Rank, Role, Square};
use super::zobrist::{castling_key, ep_file_key, piece_key, turn_key};

/// Saved state required to reverse a move or null move in O(1).
#[derive(Clone, Copy, Debug)]
pub struct UndoInfo {
    captured: Option<Role>,
    castling: CastlingRights,
    ep_square: Option<Square>,
    has_legal_ep: bool,
    halfmoves: u16,
    key: u64,
    checkers: Bitboard,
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
    kings: [Option<Square>; 2],
    turn: Color,
    castling: CastlingRights,
    ep_square: Option<Square>,
    has_legal_ep: bool,
    halfmoves: u32,
    fullmoves: u32,
    key: u64,
    checkers: Bitboard,
}

impl Default for Position {
    fn default() -> Position {
        super::notation::position_from_fen(super::notation::START_FEN).expect("START_FEN is valid")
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
        let kings = [
            (by_color[0] & by_role[Role::King.index()]).first(),
            (by_color[1] & by_role[Role::King.index()]).first(),
        ];
        let mut pos = Position {
            by_color,
            by_role,
            mailbox,
            kings,
            turn,
            castling,
            ep_square,
            has_legal_ep: false,
            halfmoves,
            fullmoves,
            key: 0,
            checkers: Bitboard::EMPTY,
        };
        pos.has_legal_ep = pos.compute_has_legal_ep();
        pos.key = pos.compute_key();
        pos.update_checkers();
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
        self.kings[color.index()]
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

    /// Pieces of the side to move that stand alone between its king and an enemy slider.
    #[inline]
    pub fn pinned(&self) -> Bitboard {
        let us = self.turn;
        let Some(king) = self.king_of(us) else {
            return Bitboard::EMPTY;
        };
        let them = self.by_color(!us);
        let occupied = self.occupied();
        let snipers = ((rook_rays(king) & self.rooks_and_queens())
            | (bishop_rays(king) & self.bishops_and_queens()))
            & them;
        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let between_bb = between(king, sniper) & occupied;
            if between_bb.any() && !between_bb.more_than_one() {
                pinned |= between_bb;
            }
        }
        pinned & self.by_color(us)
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

    /// Standard chess draw by insufficient material.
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
        let bq = self.bishops_and_queens() & theirs;
        if bq.any() {
            att |= bishop_attacks(sq, occ) & bq;
        }
        let rq = self.rooks_and_queens() & theirs;
        if rq.any() {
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

    /// Recompute `checkers` for `self.turn`.
    #[inline]
    fn update_checkers(&mut self) {
        let us = self.turn;
        let Some(king) = self.king_of(us) else {
            self.checkers = Bitboard::EMPTY;
            return;
        };
        self.checkers = self.attacks_to(king, !us, self.occupied());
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
        if (bishop_rays(enemy_king) & left).any()
            && (bishop_attacks(enemy_king, after) & behind & self.bishops_and_queens()).any()
        {
            return true;
        }
        if (rook_rays(enemy_king) & left).any()
            && (rook_attacks(enemy_king, after) & behind & self.rooks_and_queens()).any()
        {
            return true;
        }
        false
    }

    /// Whether `m` (possibly stale or corrupted from a transposition table) is pseudo-legal in
    /// `self`: origin holds our piece, flags match the piece/board geometry, target is valid, and
    /// for castling the king does not leave, cross, or land in check.
    pub fn is_pseudo_legal(&self, m: Move) -> bool {
        let from = m.from();
        let to = m.to();
        if m.raw() == 0 || from == to {
            return false;
        }
        let us = self.turn;
        let Some(piece) = self.mailbox[from.index()] else {
            return false;
        };
        if piece.color() != us {
            return false;
        }
        let flags = m.flags();
        if flags == Move::QUIET && self.mailbox[to.index()].is_some() {
            return false;
        }
        let them = !us;
        let role = piece.role();
        let occupied = self.occupied();
        let forward: i32 = match us {
            Color::White => 8,
            Color::Black => -8,
        };
        let (start_rank, promo_from_rank, back_rank) = match us {
            Color::White => (Bitboard::RANK_2, Bitboard::RANK_7, Bitboard::RANK_8),
            Color::Black => (Bitboard::RANK_7, Bitboard::RANK_2, Bitboard::RANK_1),
        };
        match flags {
            Move::QUIET => match role {
                Role::Pawn => {
                    !promo_from_rank.contains(from) && (to as i32) == (from as i32) + forward
                }
                Role::Knight => knight_attacks(from).contains(to),
                Role::Bishop => bishop_attacks(from, occupied).contains(to),
                Role::Rook => rook_attacks(from, occupied).contains(to),
                Role::Queen => queen_attacks(from, occupied).contains(to),
                Role::King => king_attacks(from).contains(to),
            },
            Move::DOUBLE_PAWN => {
                if role != Role::Pawn || !start_rank.contains(from) {
                    return false;
                }
                let expected = (from as i32) + 2 * forward;
                if (to as i32) != expected {
                    return false;
                }
                let skipped = Square::new((from as i32 + forward) as u8);
                self.mailbox[skipped.index()].is_none() && self.mailbox[to.index()].is_none()
            }
            Move::KING_CASTLE | Move::QUEEN_CASTLE => {
                if role != Role::King || self.is_check() {
                    return false;
                }
                let side = if flags == Move::KING_CASTLE {
                    CastlingSide::KingSide
                } else {
                    CastlingSide::QueenSide
                };
                if !self.castling.has(us, side) {
                    return false;
                }
                let (expected_king, expected_to, rook_sq, empty_mask, cross_sq) = match (us, side) {
                    (Color::White, CastlingSide::KingSide) => (
                        Square::E1,
                        Square::G1,
                        Square::H1,
                        Bitboard::from_square(Square::F1) | Bitboard::from_square(Square::G1),
                        Square::F1,
                    ),
                    (Color::White, CastlingSide::QueenSide) => (
                        Square::E1,
                        Square::C1,
                        Square::A1,
                        Bitboard::from_square(Square::B1)
                            | Bitboard::from_square(Square::C1)
                            | Bitboard::from_square(Square::D1),
                        Square::D1,
                    ),
                    (Color::Black, CastlingSide::KingSide) => (
                        Square::E8,
                        Square::G8,
                        Square::H8,
                        Bitboard::from_square(Square::F8) | Bitboard::from_square(Square::G8),
                        Square::F8,
                    ),
                    (Color::Black, CastlingSide::QueenSide) => (
                        Square::E8,
                        Square::C8,
                        Square::A8,
                        Bitboard::from_square(Square::B8)
                            | Bitboard::from_square(Square::C8)
                            | Bitboard::from_square(Square::D8),
                        Square::D8,
                    ),
                };
                from == expected_king
                    && to == expected_to
                    && (occupied & empty_mask).is_empty()
                    && self.mailbox[rook_sq.index()] == Some(Piece::new(us, Role::Rook))
                    && !self.is_attacked_by(cross_sq, them, occupied)
                    && !self.is_attacked_by(to, them, occupied)
            }
            Move::CAPTURE => {
                let Some(target) = self.mailbox[to.index()] else {
                    return false;
                };
                if target.color() != them || target.role() == Role::King {
                    return false;
                }
                match role {
                    Role::Pawn => {
                        !promo_from_rank.contains(from) && pawn_attacks(us, from).contains(to)
                    }
                    Role::Knight => knight_attacks(from).contains(to),
                    Role::Bishop => bishop_attacks(from, occupied).contains(to),
                    Role::Rook => rook_attacks(from, occupied).contains(to),
                    Role::Queen => queen_attacks(from, occupied).contains(to),
                    Role::King => king_attacks(from).contains(to),
                }
            }
            Move::EP_CAPTURE => {
                if role != Role::Pawn || !self.has_legal_ep || self.ep_square != Some(to) {
                    return false;
                }
                if !pawn_attacks(us, from).contains(to) || self.mailbox[to.index()].is_some() {
                    return false;
                }
                let cap_sq = m.ep_captured_square();
                self.mailbox[cap_sq.index()] == Some(Piece::new(them, Role::Pawn))
            }
            Move::PROMO_KNIGHT..=Move::PROMO_QUEEN => {
                role == Role::Pawn
                    && promo_from_rank.contains(from)
                    && back_rank.contains(to)
                    && (to as i32) == (from as i32) + forward
                    && self.mailbox[to.index()].is_none()
            }
            Move::PROMO_CAP_KNIGHT..=Move::PROMO_CAP_QUEEN => {
                role == Role::Pawn
                    && promo_from_rank.contains(from)
                    && back_rank.contains(to)
                    && pawn_attacks(us, from).contains(to)
                    && self.mailbox[to.index()]
                        .is_some_and(|t| t.color() == them && t.role() != Role::King)
            }
            _ => false,
        }
    }

    /// Whether `m` is a strictly legal move in `self` without generating the full move list.
    #[inline]
    pub fn is_legal(&self, m: Move) -> bool {
        self.is_legal_with_pinned(m, || self.pinned())
    }

    /// Like [`Position::is_legal`], invoking `get_pinned` lazily only if pin information is needed.
    #[inline]
    pub fn is_legal_with_pinned(&self, m: Move, get_pinned: impl FnOnce() -> Bitboard) -> bool {
        if !self.is_pseudo_legal(m) {
            return false;
        }
        if m.is_castle() {
            // Castling checks emptiness, non-check, and attack safety in `is_pseudo_legal`.
            return true;
        }
        let us = self.turn;
        let them = !us;
        let Some(king) = self.king_of(us) else {
            return true;
        };
        let from = m.from();
        let to = m.to();
        let occupied = self.occupied();
        if from == king {
            return !self.is_attacked_by(to, them, occupied.toggled(king));
        }
        if m.is_en_passant() {
            let captured = m.ep_captured_square();
            let after = occupied.toggled(from).toggled(captured).with(to);
            return (self.attacks_to(king, them, after).without(captured)).is_empty();
        }
        if self.checkers.more_than_one() {
            return false;
        }
        if self.checkers.any() {
            let checker = self.checkers.first().expect("single checker");
            let block_or_capture = self.checkers | between(king, checker);
            return block_or_capture.contains(to) && !get_pinned().contains(from);
        }
        let pinned = get_pinned();
        !pinned.contains(from) || aligned(from, to, king)
    }

    // ---- Low-level piece mutation helpers ----

    #[inline(always)]
    fn put_piece(&mut self, color: Color, role: Role, sq: Square) {
        let bb = Bitboard::from_square(sq);
        self.by_color[color.index()] |= bb;
        self.by_role[role.index()] |= bb;
        self.mailbox[sq.index()] = Some(Piece::new(color, role));
        if role == Role::King {
            self.kings[color.index()] =
                (self.by_color[color.index()] & self.by_role[Role::King.index()]).first();
        }
    }

    #[inline(always)]
    fn remove_piece(&mut self, color: Color, role: Role, sq: Square) {
        let bb = Bitboard::from_square(sq);
        self.by_color[color.index()] ^= bb;
        self.by_role[role.index()] ^= bb;
        self.mailbox[sq.index()] = None;
        if role == Role::King {
            self.kings[color.index()] =
                (self.by_color[color.index()] & self.by_role[Role::King.index()]).first();
        }
    }

    #[inline(always)]
    fn move_piece(&mut self, color: Color, role: Role, from: Square, to: Square) {
        let toggle = Bitboard::from_square(from) | Bitboard::from_square(to);
        self.by_color[color.index()] ^= toggle;
        self.by_role[role.index()] ^= toggle;
        self.mailbox[from.index()] = None;
        self.mailbox[to.index()] = Some(Piece::new(color, role));
        if role == Role::King {
            if self.kings[color.index()] == Some(from) {
                self.kings[color.index()] = Some(to);
            } else {
                self.kings[color.index()] =
                    (self.by_color[color.index()] & self.by_role[Role::King.index()]).first();
            }
        }
    }

    // ---- Make / Unmake ----

    /// Apply a legal move in place, returning the [`UndoInfo`] needed to reverse it.
    #[inline]
    pub fn make_move(&mut self, m: Move) -> UndoInfo {
        self.make_move_detailed(m).0
    }

    /// Apply a legal move in place, also returning the moved and captured roles read once from
    /// the pre-move mailbox.
    pub fn make_move_detailed(&mut self, m: Move) -> (UndoInfo, Role, Option<Role>) {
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
            halfmoves: self.halfmoves.min(u32::from(u16::MAX)) as u16,
            key: self.key,
            checkers: self.checkers,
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
        self.update_checkers();
        debug_assert_eq!(self.key, self.compute_key(), "incremental Zobrist mismatch");
        debug_assert_eq!(
            self.kings[0],
            (self.by_color[0] & self.by_role[Role::King.index()]).first()
        );
        debug_assert_eq!(
            self.kings[1],
            (self.by_color[1] & self.by_role[Role::King.index()]).first()
        );
        (undo, role, captured)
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
        self.halfmoves = u32::from(undo.halfmoves);
        self.key = undo.key;
        self.checkers = undo.checkers;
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
            halfmoves: self.halfmoves.min(u32::from(u16::MAX)) as u16,
            key: self.key,
            checkers: self.checkers,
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
        self.checkers = Bitboard::EMPTY;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{legal_moves, position_from_fen, START_FEN};

    fn assert_is_legal_matches_movegen(pos: &Position) {
        let legal = legal_moves(pos);
        for &m in &legal {
            assert!(
                pos.is_legal(m),
                "legal move {:?} rejected in {}",
                m,
                crate::board::fen_of(pos)
            );
        }
        // Exhaustively test every raw 16-bit move encoding is slow across many positions, so test
        // sampled pseudo-random moves plus all flags for squares involved in legal moves.
        for &m in &legal {
            for flag in 0u16..16 {
                let candidate = Move::new(m.from(), m.to(), flag);
                assert_eq!(
                    pos.is_legal(candidate),
                    legal.contains(&candidate),
                    "flag mismatch {:?} in {}",
                    candidate,
                    crate::board::fen_of(pos)
                );
            }
        }
        // Also test Move::default() (0) and diagonal/self squares.
        assert!(!pos.is_legal(Move::default()));
        let mut seed = 0xDEAD_BEEF_CAFE_BABEu64 ^ pos.key();
        for _ in 0..512 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let from = Square::new(((seed >> 16) & 63) as u8);
            let to = Square::new(((seed >> 22) & 63) as u8);
            let flag = ((seed >> 28) & 15) as u16;
            let candidate = Move::new(from, to, flag);
            assert_eq!(
                pos.is_legal(candidate),
                legal.contains(&candidate),
                "fuzz mismatch {:?} in {}",
                candidate,
                crate::board::fen_of(pos)
            );
        }
    }

    #[test]
    fn is_legal_matches_movegen_across_perft_and_edge_positions() {
        let fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            // Double check, horizontal EP pin, castling through check, promo with capture.
            "4k3/8/8/8/r2pP2K/8/8/8 b - e3 0 1",
            "4k3/8/8/8/8/5b2/8/R3K2R w KQ - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/3P4/8/8/8/8/8/4K3 b - - 0 1",
            "4rk2/3P4/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/4N3/8/8/4r3/4K3 w - - 0 1",
            "4k2r/8/8/8/8/8/4R3/4K3 b k - 0 1",
        ];
        for fen in fens {
            let mut pos = position_from_fen(fen).unwrap();
            assert_is_legal_matches_movegen(&pos);
            let moves = legal_moves(&pos);
            for (i, &m) in moves.iter().enumerate().step_by(3) {
                let undo = pos.make_move(m);
                assert_is_legal_matches_movegen(&pos);
                let replies = legal_moves(&pos);
                if let Some(&r) = replies.get(i % replies.len().max(1)) {
                    let ru = pos.make_move(r);
                    assert_is_legal_matches_movegen(&pos);
                    pos.unmake_move(r, ru);
                }
                pos.unmake_move(m, undo);
            }
        }
    }

    #[test]
    fn is_legal_rejects_every_possible_raw_move_not_in_legal_moves_on_kiwipete() {
        let pos = position_from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let legal = legal_moves(&pos);
        for raw in 0u16..=u16::MAX {
            let m = Move::new(
                Square::new((raw & 63) as u8),
                Square::new(((raw >> 6) & 63) as u8),
                raw >> 12,
            );
            assert_eq!(pos.is_legal(m), legal.contains(&m), "raw={raw:#x} m={m:?}");
        }
    }
}
