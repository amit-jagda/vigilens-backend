"""add_audio_transcripts_and_daily_summaries

Revision ID: 0030
Revises: 0029
Create Date: 2026-12-09 17:05:00.000000
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '0030'
down_revision = '0029'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'video_transcripts',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('tenant_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('gallery_media_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('gallery_media.id', ondelete='SET NULL'), nullable=True),
        sa.Column('session_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('advanced_people_analytics_sessions.id', ondelete='SET NULL'), nullable=True),
        sa.Column('camera_node_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('camera_nodes.id', ondelete='SET NULL'), nullable=True),
        sa.Column('video_name', sa.String(255), nullable=False),
        sa.Column('video_path', sa.String(512), nullable=False),
        sa.Column('camera_name', sa.String(255), nullable=True),
        sa.Column('recorded_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('recording_date', sa.Date(), nullable=False),
        sa.Column('duration_seconds', sa.Float(), nullable=True),
        sa.Column('has_audio', sa.Boolean(), server_default='true', nullable=False),
        sa.Column('status', sa.String(32), server_default='pending', nullable=False),
        sa.Column('clean_transcript', sa.Text(), nullable=True),
        sa.Column('segments', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('language', sa.String(50), nullable=True),
        sa.Column('model_used', sa.String(100), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('transcribed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('is_active', sa.Boolean(), server_default='true', nullable=False),
        sa.Column('is_delete', sa.Boolean(), server_default='false', nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('update_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    )
    op.create_index('ix_video_transcripts_tenant_id', 'video_transcripts', ['tenant_id'])
    op.create_index('ix_video_transcripts_gallery_media_id', 'video_transcripts', ['gallery_media_id'])
    op.create_index('ix_video_transcripts_session_id', 'video_transcripts', ['session_id'])
    op.create_index('ix_video_transcripts_recorded_at', 'video_transcripts', ['recorded_at'])
    op.create_index('ix_video_transcripts_recording_date', 'video_transcripts', ['recording_date'])

    op.create_table(
        'daily_audio_summaries',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('tenant_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('summary_date', sa.Date(), nullable=False),
        sa.Column('status', sa.String(32), server_default='pending', nullable=False),
        sa.Column('summary_markdown', sa.Text(), nullable=True),
        sa.Column('key_topics', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('highlights', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('video_count', sa.Integer(), server_default='0', nullable=False),
        sa.Column('transcribed_video_count', sa.Integer(), server_default='0', nullable=False),
        sa.Column('model_used', sa.String(100), nullable=True),
        sa.Column('generation_mode', sa.String(32), server_default='manual', nullable=False),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('generated_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('is_active', sa.Boolean(), server_default='true', nullable=False),
        sa.Column('is_delete', sa.Boolean(), server_default='false', nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('update_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.UniqueConstraint('tenant_id', 'summary_date', name='uq_daily_audio_summaries_tenant_date'),
    )
    op.create_index('ix_daily_audio_summaries_tenant_id', 'daily_audio_summaries', ['tenant_id'])
    op.create_index('ix_daily_audio_summaries_summary_date', 'daily_audio_summaries', ['summary_date'])

    op.create_table(
        'audio_summary_settings',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('tenant_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('auto_transcribe_enabled', sa.Boolean(), server_default='true', nullable=False),
        sa.Column('auto_summary_enabled', sa.Boolean(), server_default='false', nullable=False),
        sa.Column('timezone', sa.String(64), server_default='Asia/Kolkata', nullable=False),
        sa.Column('is_active', sa.Boolean(), server_default='true', nullable=False),
        sa.Column('is_delete', sa.Boolean(), server_default='false', nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('update_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.UniqueConstraint('tenant_id', name='uq_audio_summary_settings_tenant_id'),
    )
    op.create_index('ix_audio_summary_settings_tenant_id', 'audio_summary_settings', ['tenant_id'])


def downgrade() -> None:
    op.drop_index('ix_audio_summary_settings_tenant_id', table_name='audio_summary_settings')
    op.drop_table('audio_summary_settings')
    op.drop_index('ix_daily_audio_summaries_summary_date', table_name='daily_audio_summaries')
    op.drop_index('ix_daily_audio_summaries_tenant_id', table_name='daily_audio_summaries')
    op.drop_table('daily_audio_summaries')
    op.drop_index('ix_video_transcripts_recording_date', table_name='video_transcripts')
    op.drop_index('ix_video_transcripts_recorded_at', table_name='video_transcripts')
    op.drop_index('ix_video_transcripts_session_id', table_name='video_transcripts')
    op.drop_index('ix_video_transcripts_gallery_media_id', table_name='video_transcripts')
    op.drop_index('ix_video_transcripts_tenant_id', table_name='video_transcripts')
    op.drop_table('video_transcripts')
